from copy import deepcopy
from pathlib import Path
import json
from vllm.logger import DEFAULT_LOGGING_CONFIG
cfg = deepcopy(DEFAULT_LOGGING_CONFIG)
cfg["loggers"]["vllm_rlt.core.pd_nixl"]={"handlers":["vllm"],"level":"INFO","propagate":False}
Path(__file__).with_name("plugin-logger.json").write_text(json.dumps(cfg,indent=2))
