"""Read physical cache capacity once on each qualification worker."""

import os


class ResourceObserver:
    def qualification_resources(self):
        r = self.model_runner
        kv = r.kv_cache_config
        cfg = r.vllm_config.cache_config
        # Hybrid allocation records can all describe the same entire backing.
        stores = {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in r.kv_caches_by_layer.values()
            if t.device == r.device
        }
        return dict(
            role=os.environ["RLT_PD_ROLE"],
            blocks=kv.num_blocks,
            configured_bytes=cfg.kv_cache_memory_bytes,
            extensible=cfg.enable_extensible_kv_cache,
            memory_fraction=cfg.gpu_memory_utilization,
            groups=[
                dict(
                    names=list(g.layer_names),
                    block_size=g.block_size,
                    page_bytes=g.page_size_bytes,
                    manager=g.manager_cls.__name__,
                )
                for g in kv.kv_cache_groups
            ],
            backing_sizes=sorted(stores.values()),
            allocated_bytes=sum(stores.values()),
        )
