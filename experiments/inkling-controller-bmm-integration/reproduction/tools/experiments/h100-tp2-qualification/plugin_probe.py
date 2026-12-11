import faulthandler
import json
import os
import signal
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from observer import Observer
from witness import Metadata


class Plugin(Metadata, Observer):
    def controller_widths(self, on):
        from vllm_rlt.models.inkling2 import controller
        if on:
            original = controller.bmm_batch_invariant
            self._observed_shapes = set()
            def record(x, weight):
                self._observed_shapes.add(tuple(x.shape))
                return original(x, weight)
            self._original_down = original
            controller.bmm_batch_invariant = record
            return True
        controller.bmm_batch_invariant = self._original_down
        return sorted(self._observed_shapes)

    def arm_fault(self):
        from vllm.distributed import get_tp_group
        from vllm_rlt.worker.cuda_graph import _FullGraphMetadata, _GraphEntry

        rank = get_tp_group().rank_in_group
        dest = Path(os.environ["QUAL_DATA"])
        if os.environ.get("QUAL_GATE") != "fail-stop":
            raise ValueError("requires disposable instance")
        mgr = self.model_runner._loop_cudagraph_manager
        if not mgr.tp_decode_padding or 4 not in mgr.full_decode_sizes:
            raise ValueError("unqualified service")
        self._stack_file = (dest / f"stack-{rank}.log").open("a")
        faulthandler.register(signal.SIGUSR2, file=self._stack_file, all_threads=True)

        def mark(name, plan):
            path = dest / f"fault-{rank}-{name}.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(
                json.dumps(dict(pid=os.getpid(), ts=time.time(), plan=plan))
            )
            temp.replace(path)

        import torch.distributed as dist

        if dist.is_initialized():
            import vllm.v1.executor.multiproc_executor as mp_executor

            def instrument(obj, name):
                original = getattr(obj, name)

                def traced(*a, **kw):
                    with (dest / f"shutdown-r{rank}.jsonl").open("a", buffering=1) as f:
                        print(
                            json.dumps(dict(event=name, phase="enter", ts=time.time())),
                            file=f,
                        )
                        result = original(*a, **kw)
                        print(
                            json.dumps(
                                dict(event=name, phase="return", ts=time.time())
                            ),
                            file=f,
                        )
                    return result

                setattr(obj, name, traced)

            instrument(mp_executor.WorkerProc, "shutdown")
            instrument(mp_executor, "destroy_model_parallel")
            instrument(mp_executor, "destroy_distributed_environment")
            instrument(dist, "destroy_process_group")
        orig = mgr.run

        def observe(variant, step, fn, *xs, **kwargs):
            spans = step.ordered_spans
            if not (
                step.requires_tp_replay
                and len(spans) == 3
                and step.num_tokens_after_padding == 4
                and all("faultwave" in s.request_id for s in spans)
            ):
                return orig(variant, step, fn, *xs, **kwargs)
            plan = [
                step.op.value,
                [[s.request_id, s.depth, s.token_start] for s in spans],
                4,
            ]
            mark("selected", plan)

            def eager(*args, **kw):
                mark("eager", plan)
                raise RuntimeError("unexpected local eager execution")

            # Only interpose on an already selected live replay. Preserve the production fallback/exit path.
            with ExitStack() as hooks:
                if rank == 0:
                    import torch

                    # Quiesce earlier work while the other worker is at this same step.
                    torch.cuda.synchronize()
                    replay = torch.cuda.CUDAGraph.replay

                    def submitted(graph):
                        result = replay(graph)
                        mark("submitted", plan)
                        # Do not enqueue any later stage before sampling this graph.
                        end = time.monotonic() + 65
                        while not (dest / "fault-1-injected.json").exists():
                            if time.monotonic() >= end:
                                raise RuntimeError(
                                    "UNCOVERED peer collective observation"
                                )
                            time.sleep(0.02)
                        return result

                    hooks.enter_context(
                        patch.object(torch.cuda.CUDAGraph, "replay", submitted)
                    )
                    stage = _GraphEntry.stage_inputs

                    def bound(entry, inputs):
                        result = stage(entry, inputs)
                        mark("bound", plan)
                        return result

                    hooks.enter_context(
                        patch.object(_GraphEntry, "stage_inputs", bound)
                    )
                else:
                    stage = _FullGraphMetadata.stage

                    def reject(entry, metadata):
                        result = stage(entry, metadata)
                        if result is None:
                            raise RuntimeError("unexpected pre-existing bind failure")
                        end = time.monotonic() + 60
                        other = dest / "fault-0-collective.json"
                        while not other.exists() and time.monotonic() < end:
                            time.sleep(0.01)
                        if (
                            not other.exists()
                            or json.loads(other.read_text())["plan"] != plan
                        ):
                            raise RuntimeError(
                                "UNCOVERED missing matching active rank 0 NCCL kernel"
                            )
                        mark("injected", plan)
                        return None

                    hooks.enter_context(
                        patch.object(_FullGraphMetadata, "stage", reject)
                    )
                return orig(variant, step, eager, *xs, **kwargs)

        mgr.run = observe
        mark("armed", [])
        return rank

    def profile_width(self, label, live=0):
        import torch
        from vllm.distributed import get_tp_group

        rank = get_tp_group().rank_in_group
        root = Path(os.environ["QUAL_DATA"])
        mgr = self.model_runner._loop_cudagraph_manager
        if label == "off":
            self._kernel_hook.stop()
            return sorted(self._kernel_seen)
        if os.environ.get("QUAL_COST") != "1":
            raise ValueError("diagnostic service required")
        original = mgr.run
        self._kernel_seen = set()

        def probe(variant, step, fn, *xs, **kw):
            spans = step.ordered_spans
            key = step.op.value + str(spans[0].depth)
            if (
                key in self._kernel_seen
                or len(spans) != live
                or any(s.prefill for s in spans)
            ):
                return original(variant, step, fn, *xs, **kw)
            self._kernel_seen.add(key)
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                result = original(variant, step, fn, *xs, **kw)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(root / f"kernels-{label}-{key}-r{rank}.json"))
            return result

        self._kernel_hook = patch.object(mgr, "run", probe)
        self._kernel_hook.start()
        return rank
