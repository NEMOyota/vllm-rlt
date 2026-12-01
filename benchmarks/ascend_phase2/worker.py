"""One process and one runtime per task. Invoked by absolute path."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    out = Path(sys.argv[1])
    job = json.loads(sys.argv[2])
    manifest = json.loads((out / "manifest.json").read_text())
    core = Path.cwd()
    sys.path.insert(0, str(core))
    import vllm_rlt

    if Path(vllm_rlt.__file__).resolve().parents[1] != core:
        raise RuntimeError("wrong inference checkout")
    sys.path.insert(0, str(ROOT))
    import torch
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version

    from benchmarks.ascend_phase2 import scenarios, workload
    from benchmarks.incremental_prefix_hash import git, save
    from vllm_rlt.models import OuroForCausalLM

    sha = git(core, "rev-parse", "HEAD")
    if sha != manifest["revisions"]["upstream" if job["arm"] == "A" else "candidate"]:
        raise RuntimeError("runtime SHA mismatch")
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    affinity = sorted(os.sched_getaffinity(0))
    if affinity != job["affinity"] or torch.npu.device_count() != 1:
        raise RuntimeError("wrong CPU affinity or device visibility")
    identity = dict(
        sha=sha,
        card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        local=0,
        chip=torch.npu.get_device_name(0),
        pid=os.getpid(),
        affinity=affinity,
        hf32=False,
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        cann=str(get_cann_version()),
    )
    kind = job["kind"]
    if kind in ("hit-control", "c4-trace", "fia-hit", "turn-control"):
        mismatches = [k for k, value in job["expected_identity"].items() if identity[k] != value]
        if mismatches:
            raise RuntimeError(f"environment differs from original B3 matrix: {mismatches}")
    ckpt = Path(manifest["checkpoint"])
    with torch.inference_mode():
        if kind == "fia":
            data = scenarios.operator_probe()
        elif kind == "hf" and not manifest["hf_snapshot"]:
            data = dict(status="SKIP", reason="official HF snapshot unassigned")
        else:
            model = OuroForCausalLM.from_pretrained(
                ckpt, device="npu:0", dtype=torch.bfloat16
            ).eval()
            if model.config.num_hidden_layers != 24 or model.config.total_ut_steps != 4:
                raise AssertionError("unexpected Ouro geometry")
            if kind in ("time", "audit"):
                data = workload.performance(model, job["case"], job["arm"], kind == "audit")
            elif kind == "w4-operator":
                from benchmarks.ascend_phase2.w4_capture import Capture

                probe = Capture(out / job["mode"], job["mode"], job.get("selected"), identity)
                data = workload.performance(
                    model,
                    "W4",
                    "B",
                    True,
                    paged_prefill=job["mode"] != "B0",
                    observer=probe.install,
                )
            elif kind == "w4-off-no-fia":
                data = workload.performance(model, "W4", "B", True, paged_prefill=False)
            elif kind in ("hit-control", "c4-trace"):
                from benchmarks.ascend_phase2.hit_controls import observe_target

                observer = observe_target
                if kind == "c4-trace":
                    from functools import partial

                    from benchmarks.ascend_phase2.c4_capture import capture

                    observer = partial(
                        capture,
                        folder=out / job["name"],
                        arm=job["arm"],
                        start=job["start"],
                        stop=job["stop"],
                        selected=job.get("selected"),
                    )
                data = scenarios.numerical_case(
                    model,
                    job["seed"],
                    job["arm"],
                    scenarios.FULL[job["case"]],
                    paged_prefill=False,
                    observe=observer,
                )
            elif kind == "fia-hit":
                from benchmarks.ascend_phase2.fia_hit_capture import Probe
                from benchmarks.ascend_phase2.hit_controls import PROBES
                from benchmarks.fia_hit_replay import replay

                case = next(p for p in PROBES[1:] if p.case == job["case"])
                probe = Probe(case, job["paged"], out / job["name"])
                try:
                    data = scenarios.numerical_case(
                        model,
                        case.seed,
                        "D",
                        scenarios.FULL[case.case],
                        paged_prefill=probe.fia,
                        observe_donor=probe.donor,
                        observe=probe.target,
                    )
                    if probe.fia:
                        frozen = torch.load(
                            probe.out / "call.pt", weights_only=True, map_location="cpu"
                        )
                        data["replay"] = replay(
                            frozen, torch_npu.npu_fused_infer_attention_score, "npu:0"
                        )
                        save(probe.out / "replay.json", data["replay"])
                except ValueError as exc:
                    data = dict(status="DIAGNOSTIC", reason=str(exc), proof=probe.proof)
            elif kind == "matrix":
                data = scenarios.numerical(model, job["seed"], job["arm"])
            elif kind == "turn-control":
                from benchmarks.ascend_phase2.turn_capture import control

                try:
                    data = control(model, job, out / job["name"])
                except ValueError as exc:
                    data = dict(status="DIAGNOSTIC", reason=str(exc))
            elif kind == "dialogue":
                data = scenarios.dialogue(model, job["seed"], job.get("long", False))
            elif kind == "boundary":
                data = scenarios.boundaries(model)
            elif kind == "hf":
                data = scenarios.hf_reference(model, ckpt, Path(manifest["hf_snapshot"]))
            elif kind == "stability":
                data = scenarios.stability(model, job["case"], job["cycles"])
            else:
                raise ValueError(kind)
    save(
        out / (job["name"] + ".json"),
        dict(job=job, identity=identity, status=data.get("status", "PASS"), data=data),
    )


if __name__ == "__main__":
    main()
