"""Build vLLM configs on a machine with a visible driver. No engine or connector is created."""

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

import launch


def child(arm, role):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.usage.usage_lib import UsageContext

    cmd, _ = launch.config(arm, role, Path.cwd())
    sys.argv = ["vllm", *cmd[3:]]
    if launch.spec(arm)[2]:
        from vllm.entrypoints.cli.main import main
    else:
        import vllm_rlt
        from vllm_rlt.entrypoints.cli import main

        assert Path(vllm_rlt.__file__).resolve().is_relative_to(launch.source(arm))
        assert any(
            p.value == "vllm_rlt.plugin:register"
            for p in importlib.metadata.entry_points(group="vllm.general_plugins", name="rlt")
        )

    captured = []

    def check(args):
        if args.model_tag:
            args.model = args.model_tag
        engine = AsyncEngineArgs.from_cli_args(args)
        cfg = engine.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
        sched = cfg.scheduler_config
        graph = cfg.compilation_config
        entry = dict(
            arm=arm,
            role=role,
            klass=sched.get_scheduler_cls().__name__,
            async_mode=sched.async_scheduling,
            hybrid=not sched.disable_hybrid_kv_cache_manager,
            tokens=sched.max_num_batched_tokens,
            chunk=sched.enable_chunked_prefill,
            seqs=sched.max_num_seqs,
            eager=cfg.model_config.enforce_eager,
            mode=str(graph.cudagraph_mode),
            prefix=cfg.cache_config.enable_prefix_caching,
            grow=cfg.cache_config.enable_extensible_kv_cache,
            kv=cfg.kv_transfer_config.kv_role if cfg.kv_transfer_config else "local",
            degree=cfg.parallel_config.tensor_parallel_size,
            backoff=cfg.num_reprefillable_tokens,
            depth=cfg.model_config.hf_text_config.num_loop_passes,
            blocks=cfg.cache_config.num_gpu_blocks_override,
            widths=graph.decode_cudagraph_capture_request_sizes,
            pw=graph.prefill_cudagraph_capture_token_sizes,
        )
        print("CONFIG", json.dumps(entry), flush=True)
        assert not entry["async_mode"] and entry["hybrid"] and entry["backoff"] == 0
        assert entry["tokens"] == 512 and entry["seqs"] == launch.SEQS and entry["chunk"]
        assert (
            not entry["prefix"]
            and not entry["grow"]
            and entry["blocks"] == launch.cfg(arm, role)["blocks"]
            and entry["depth"] == 3
        )
        t = launch.cfg(arm, role)
        assert entry["klass"] == (
            "LoopScheduler"
            if t["dual"]
            else "Scheduler"
            if t["native"]
            else "AuditScheduler"
            if t["life"]
            else "InklingNixlScheduler"
        ), entry
        assert entry["kv"] == (
            "local" if t["dual"] else "kv_producer" if role == "P" else "kv_consumer"
        )
        if not t["dual"]:
            assert (
                cfg.kv_transfer_config.get_from_extra_config("rlt_graph_padding", False) == t["pad"]
            )
        assert entry["eager"] == t["eager"] and graph.cudagraph_mode == getattr(
            CUDAGraphMode, t["mode"]
        ), entry
        if t["pw"]:
            assert entry["pw"] == t["pw"]
        if t["widths"]:
            assert entry["widths"] == t["widths"]
        captured.append(True)

    ServeSubcommand.cmd = staticmethod(check)
    main()
    assert captured == [True]


if __name__ == "__main__":
    if len(sys.argv) == 3:
        child(sys.argv[1], sys.argv[2])
    else:
        result = 0
        seen = set()
        configs = []
        for a in launch.OPTIONS:
            for r in ("P", "D"):
                key = (r, json.dumps(launch.cfg(a, r), sort_keys=True))
                if key not in seen:
                    configs.append((a, r))
                    seen.add(key)
        for arm, role in configs:
            _, env = launch.config(arm, role, Path.cwd())
            env["CUDA_VISIBLE_DEVICES"] = "0"
            env.pop("VLLM_LOGGING_CONFIG_PATH", None)
            step = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), arm, role],
                env={**os.environ, **env},
                timeout=105,
            )
            print("CHECK", arm, role, step.returncode, flush=True)
            result |= int(step.returncode != 0)
        sys.exit(result)
