# Hardware, model and experiment settings

| Setting | Value |
| --- | --- |
| Machines | One eight-card Ascend 910B3 server (64 GB nominal HBM per card), one eight-card Ascend 910B4 (32 GB per card). Each worker uses a single physical card. |
| Software | CANN 9.0.0, PyTorch 2.9.0+cpu, torch_npu 2.9.0.post2, HF32 disabled |
| Model and sampling | Ouro-1.4B, native BF16, greedy, min/max loops 4, exit_threshold 1.0 |
| Runtime | Synchronous single-stream ascend_eager, packed prefill, four last_exited KV depths, 16-token blocks, full reservation |
| Weight identity | model.safetensors SHA-256 58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af. config.json SHA-256 ce9cc13da41591b8b4deca053d7dfee06424c0228628ee862ea86d725bc163f3 on both machines. Original checkpoint download revision unrecorded. |

| Workload | Input/output | Clients / resident limit | Shared prefix | Physical blocks | Chunk / step budget | Rounds |
| --- | --- | --- | --- | ---: | --- | ---: |
| W1 | 128/128 | 1/1 | 96 | 128 | 256/128 | 2 |
| W2 | 128/128 | 32/32 | 96 | 2112 | 256/4096 | 2 |
| W3 | 4096/128 | 1/1 | 3072 | 2112 | 256/256 | 2 |
| W4 | 4096/128 | 32/32 | 3072 | 5280 | 256/1024 | 4 |
| W5 | 1024/512 | 8/8 | 768 | 3456 | 256/2048 | 2 |

W1–W5 use seed 797543261. All targets arrive before the first engine step. Each arm starts a new process on the same card and CPU set as its partners. All arms run disjoint warmup followed by a drain and cache clear. D builds a zero-hit shared-prefix primer with a one-token output budget. Target timing spans submission through synchronized drain. Primer-inclusive throughput adds primer wall time to the denominator and counts target outputs. Effective prefill throughput divides scheduled rows by the entire target cohort wall time. Timing rounds use ABCD and DCBA, plus BADC and CDAB on W4. Each workload has a separate mechanism audit per arm.

Numerical seed set: 114281796, 273728779, 355234819, 421559278, 641794792, 770929007, 797543261, 1179450028, 1560366951, 1727668039. Numerical C uses an unrelated donor, D uses the matching historical donor and the fixture's designated churn. [B3 manifest](910B3.json) · [B4 manifest](910B4.json) · [Frozen protocol](https://github.com/NEMOyota/vllm-rlt/blob/adbb3c3/docs/ascend-prefix-phase2.md)
