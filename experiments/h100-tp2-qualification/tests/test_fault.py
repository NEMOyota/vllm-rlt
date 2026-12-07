"""CPU control-flow tests against the pinned #257 fallback. No process group or GPU."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from plan import KIT

sys.path.insert(0, str(KIT / "history"))


class Binding(unittest.TestCase):
    def test_only_required_live_replay_enters_production_failstop(self):
        import vllm.distributed as vd
        from plugin_probe import Plugin
        from vllm_rlt.core.loop_types import LoopOp
        from vllm_rlt.worker.cuda_graph import (
            LoopCudaGraphManager,
            _FullGraphMetadata,
            _GraphEntry,
        )

        spans = [
            NS(request_id=f"faultwaves{n}", depth=0, token_start=3) for n in range(3)
        ]
        step = NS(
            ordered_spans=spans,
            op=LoopOp.PRELUDE,
            requires_tp_replay=True,
            num_tokens_after_padding=4,
        )
        eager_calls = []

        def run(variant, step, fn, *xs, **kw):
            if meta.stage({}) is None:
                return LoopCudaGraphManager._fallback(
                    step, "incompatible metadata", fn, xs
                )
            entry.stage_inputs(())
            return 12

        meta = object.__new__(_FullGraphMetadata)
        entry = object.__new__(_GraphEntry)
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(os.environ, QUAL_GATE="fail-stop", QUAL_DATA=td),
            patch("faulthandler.register"),
            patch("torch.cuda.synchronize"),
            patch.object(_FullGraphMetadata, "stage", return_value={}),
            patch.object(_GraphEntry, "stage_inputs", return_value=None),
        ):
            directory = Path(td)
            for rank in (0, 1):
                manager = NS(
                    run=run, full_decode_sizes=[1, 2, 4], tp_decode_padding=True
                )
                worker = NS(model_runner=NS(_loop_cudagraph_manager=manager))
                with patch.object(
                    vd, "get_tp_group", return_value=NS(rank_in_group=rank)
                ):
                    self.assertEqual(Plugin.arm_fault(worker), rank)
                try:
                    step.requires_tp_replay = False
                    self.assertEqual(manager.run(None, step, eager_calls.append), 12)
                    self.assertFalse(
                        (directory / f"fault-{rank}-selected.json").exists()
                    )
                    step.requires_tp_replay = True
                    if rank == 0:
                        self.assertEqual(
                            manager.run(None, step, eager_calls.append), 12
                        )
                    else:
                        # Simulate the supervising sampler only; no GPU or NCCL evidence.
                        import shutil

                        shutil.copy(
                            directory / "fault-0-bound.json",
                            directory / "fault-0-collective.json",
                        )
                        with self.assertRaisesRegex(
                            SystemExit, "Required TP graph replay failed"
                        ):
                            manager.run(None, step, eager_calls.append)
                finally:
                    worker._stack_file.close()
            a, b = [
                json.loads((directory / f).read_text())
                for f in ("fault-0-bound.json", "fault-1-injected.json")
            ]
            self.assertEqual(a["plan"], b["plan"])
            self.assertFalse(eager_calls)
            self.assertFalse(list(directory.glob("fault-*-eager.json")))
