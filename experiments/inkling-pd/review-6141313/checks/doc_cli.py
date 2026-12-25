"""Parse commands extracted from the docs, stopping before engine creation."""
from pathlib import Path
from unittest.mock import patch
import shlex
import sys
import re
from vllm_rlt.entrypoints.cli import main
from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import NixlPullConnector
doc = Path("docs/inkling-pd.md").read_text()
tick = chr(96)
cmd = doc.split(tick*3 + 'bash\n')[1].split(tick*3)[0].replace('\\\n',' ')
cmd = cmd.replace('$HTTP_HOST','127.0.0.1').replace('$HTTP_PORT','8100').replace('$MODEL_DIR','inkling')
graph_flags = re.findall(r"--compilation-config '[^']+'",doc)
assert len(graph_flags)==2
for role, flag, mode in [('kv_consumer',graph_flags[0],'FULL_DECODE_ONLY'),('kv_producer',graph_flags[1],'PIECEWISE')]:
    for alias in ['NixlConnector','NixlPullConnector']:
        for eager in (True,False):
            line=cmd.replace('kv_producer',role).replace("NixlConnector",alias)
            if not eager: line=line.replace('--enforce-eager',flag)
            with patch.object(sys,'argv',shlex.split(line)), patch.object(ServeSubcommand,'cmd') as run:
                main()
                run.assert_called_once()
                args = AsyncEngineArgs.from_cli_args(run.call_args.args[0])
                assert args.scheduler_cls=='vllm_rlt.core.pd_nixl.InklingNixlScheduler'
                assert args.worker_cls=='vllm_rlt.worker.gpu_worker.LoopWorker'
                assert args.async_scheduling is False and args.enforce_eager is eager
                assert args.enable_prefix_caching is False and args.enable_extensible_kv_cache is False
                assert args.kv_transfer_config.kv_role == role
                assert KVConnectorFactory.get_connector_class(args.kv_transfer_config) is NixlPullConnector
                assert eager or args.compilation_config.cudagraph_mode.name == mode
                print(role, alias, "eager" if eager else mode, "OK")
