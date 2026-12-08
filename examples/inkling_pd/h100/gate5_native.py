"""Native-only, read-only worker RPCs. No per-request instrumentation."""

from gate5_resources import ResourceObserver
from native_batch_probe import NativeBatchObserver


class NativeObserver(ResourceObserver):
    def native_batch_identity(self):
        identity = NativeBatchObserver.native_batch_identity(self)
        runner = self.model_runner
        scheduler = runner.vllm_config.scheduler_config.get_scheduler_cls()
        connector = type(runner.kv_connector.kv_connector)
        core = runner.get_model().model.loop_core
        identity.update(
            scheduler=f"{scheduler.__module__}.{scheduler.__name__}",
            connector=f"{connector.__module__}.{connector.__name__}",
            core_layers=list(core),
        )
        return identity
