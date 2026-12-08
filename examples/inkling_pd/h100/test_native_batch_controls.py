import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from native_batch_controls import geometry, plan, prompts, run_wave, save, summarize
from native_batch_probe import NativeBatchObserver


def make_step(wave, order, start, end):
    fixed = prompts()
    size = end - start
    offsets = [i * size for i in range(len(order) + 1)]
    return dict(
        wave=wave,
        order=order,
        slots=list(range(len(order))),
        offsets=offsets,
        ids=[f"cmpl-nb-{wave}-r{r}end-0" for r in order],
        actual=offsets[-1],
        padded=offsets[-1],
        shape=[offsets[-1]],
        positions=list(range(start, end)) * len(order),
        tokens=[t for r in order for t in fixed[r][start:end]],
        logits_indices=[n - 1 for n in offsets[1:]],
    )


class NativeBatchTests(unittest.TestCase):
    def test_identity_rpc_returns_plain_version_string(self):
        recorder = NativeBatchObserver()
        model = SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(num_loop_passes=3, loop_share_cache=False))
        )
        recorder.model_runner = SimpleNamespace(
            get_model=lambda: model,
            model_config=SimpleNamespace(dtype=torch.bfloat16, enforce_eager=True),
        )
        with (
            patch("torch.cuda.get_device_name", return_value="H100"),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(uuid="gpu")),
            patch("torch.cuda.get_device_capability", return_value=(9, 0)),
        ):
            value = recorder.native_batch_identity()["torch"]
        self.assertIs(type(value), str)
        self.assertEqual(value, str(torch.__version__))

    def test_client_sends_frozen_token_ids_and_one_token(self):
        bodies = []

        def post(url, json, timeout):
            bodies.append(json)
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: dict(
                    id=json["request_id"],
                    choices=[dict(token_ids=[71], prompt_token_ids=json["prompt"])],
                    usage=dict(prompt_tokens=128),
                ),
            )

        fixed = prompts()
        with patch("native_batch_controls.requests.post", post):
            result = run_wave("http://localhost", "b0", 4, fixed)
        self.assertEqual([r["row"] for r in result], list(range(4)))
        for body in bodies:
            self.assertIn(body["prompt"], fixed[:4])
            self.assertEqual(
                (body["max_tokens"], body["temperature"], body["add_special_tokens"]), (1, 0, False)
            )

    def test_partial_prefill_and_row_reordering(self):
        first = make_step("b0", [0, 1], 0, 50)
        last = make_step("b0", [1, 0], 50, 128)
        sample = dict(rid=last["ids"][1], row=1, logits_row=1, logits_index=155)
        self.assertEqual(len(geometry([first, last], sample, prompts(), 2, "b0")), 2)
        last["tokens"][-1] += 1
        with self.assertRaises(ValueError):
            geometry([first, last], sample, prompts(), 2, "b0")
        with self.assertRaises(ValueError):
            geometry([first], sample, prompts(), 2, "b0")

    def test_server_cannot_silently_replace_target_prompt(self):
        fixed = prompts()
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: dict(
                choices=[dict(token_ids=[71], prompt_token_ids=fixed[1])],
                usage=dict(prompt_tokens=128),
            ),
        )
        with (
            patch("native_batch_controls.requests.post", return_value=response),
            self.assertRaisesRegex(ValueError, "frozen prompt"),
        ):
            run_wave("http://localhost", "a0", 1, fixed)

    def test_probe_is_reversible_and_captures_pre_sampler_logits(self):
        step = make_step("b0", [1, 0], 0, 128)
        batch = SimpleNamespace(
            req_ids=step["ids"],
            num_tokens=256,
            num_tokens_after_padding=256,
            input_ids=torch.tensor(step["tokens"]),
            positions=torch.tensor(step["positions"]),
            query_start_loc_np=np.array(step["offsets"]),
            idx_mapping_np=np.array([2, 7]),
            cu_num_logits_np=np.array([0, 1, 2]),
            logits_indices=torch.tensor([127, 255]),
        )

        class Sampler:
            def __call__(self, logits, batch):
                result = logits.argmax(-1, keepdim=True)
                logits.zero_()
                return SimpleNamespace(sampled_token_ids=result)

        recorder = NativeBatchObserver()
        runner = SimpleNamespace(prepare_inputs=lambda: batch, sampler=Sampler())
        recorder.model_runner = runner
        original = runner.prepare_inputs
        call = Sampler.__call__
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, NATIVE_BATCH_OUT=tmp):
            recorder.native_batch_probe(True)
            try:
                self.assertIs(runner.prepare_inputs(), batch)
                logits = torch.tensor([[3.0, 2.0, 1.0], [1.0, 4.0, 2.0]])
                runner.sampler(logits, batch)
                path = Path(tmp)
                np.testing.assert_array_equal(np.load(path / "b0.npy"), [1.0, 4.0, 2.0])
                sample = json.loads((path / "samples.jsonl").read_text())
                measured = json.loads((path / "steps.jsonl").read_text())
                self.assertEqual(
                    geometry([measured], sample, prompts(), 2, "b0")[0]["slots"], [2, 7]
                )
                self.assertEqual(sample["sampled"], 1)
            finally:
                recorder.native_batch_probe(False)
            self.assertIs(runner.prepare_inputs, original)
            self.assertIs(Sampler.__call__, call)

    def test_analysis_groups_observed_layout_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            on = {}
            off = {}
            waves = plan()
            self.assertEqual(len(waves), 25)
            with (
                (out / "steps.jsonl").open("w") as steps,
                (out / "samples.jsonl").open("w") as samples,
            ):
                for wave, width in waves:
                    # Two client widths can give the target exactly the same hardware batch.
                    for i in range(width):
                        s = make_step(wave, [i], 0, 128)
                        print(json.dumps(s), file=steps)
                    values = np.array([2.0, 3.0, -np.inf], dtype="f4")
                    if wave == "e10":
                        values[0] = 4.0
                    token = int(values.argmax())
                    np.save(out / (wave + ".npy"), values)
                    print(
                        json.dumps(
                            dict(
                                wave=wave,
                                rid=f"cmpl-nb-{wave}-r0end-0",
                                row=0,
                                logits_row=0,
                                logits_index=127,
                                sampled=token,
                                shape=[1, 3],
                            )
                        ),
                        file=samples,
                    )
                    on[wave] = [dict(row=i, token=token) for i in range(width)]
                    off[wave] = [dict(row=i, token=1) for i in range(width)]
            save(out / "on.json", on)
            save(out / "off.json", off)
            result = summarize(out, prompts())
            self.assertEqual(result["distinct_recorded_target_geometries"], 1)
            self.assertEqual(result["target_shape_contrast"], "UNOBSERVED")
            self.assertEqual(result["identical_recorded_geometry"][0]["distinct_vectors"], 2)
            self.assertEqual(result["off_on_target_mismatches"], ["e10"])
            self.assertEqual(result["waves"]["e10"]["margin"], 1.0)
            (out / "samples.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "waves"):
                summarize(out, prompts())
