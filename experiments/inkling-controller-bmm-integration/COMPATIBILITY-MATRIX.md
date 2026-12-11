# Compatibility

| Configuration | Evidence |
|---|---|
| Feature disabled | Native blend retained. Full CPU suite and SM86 standalone Graph service. |
| Inkling-2 Mini VarLoop, 24 layers, BF16, full three-pass Direct, TP2 | SM86 operator replay, controller semantic checks and real model startup. See TEST-REPORT for joint acceptance. |
| TP4 / SM90 | Guard allows the qualified architecture. Historical H100 operator and model results apply to the earlier implementation. Production-style binding has no new H100 result. |
| Unsupported deployments | Explicit enablement is checked at startup. See configuration and binder tests for model, dtype, topology, speculative execution, LoRA, pipeline and global batch-invariant mode. No per-stage fallback. |
| PR #266 | Clean source integration and 48 targeted CPU passes. No joint GPU result. |
| PR #257 | Experimental integration includes 8388958 and the upstream positions_index and graph return-contract reconciliation. Independent feature branch has no padding dependency. |
