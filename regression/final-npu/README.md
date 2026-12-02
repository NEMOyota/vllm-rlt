# Final targeted Ascend regression

Both servers tested commit `145e71fdae0d156712cbac1233d0b6feceec83fa`, complete Git tree `2b875dc5ab18b28e55c1b1c495c0457bf77d9b2d`. Each server reported a clean checkout before and after pytest. Both used physical card 0 as the only visible NPU, mapped to process device 0. [Tested PR commit](https://github.com/NEMOyota/vllm-rlt/commit/145e71fdae0d156712cbac1233d0b6feceec83fa) · [Pinned runner](https://github.com/NEMOyota/vllm-rlt/blob/8622e3152eb11739718efd16a0e0547cdeb80124/regression/run_final_ascend.py) · [Frozen selection](https://github.com/NEMOyota/vllm-rlt/blob/00340f2168df8804836d0477bd70a9828c7e5f5c/regression/selected-npu-tests.txt)

| Device | Collected | Passed | Failed | Errors | Skipped | JUnit suite (s) | Pytest process (s) | Full runner (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 910B3 | 29 | 29 | 0 | 0 | 0 | 100.534 | 114.344 | 499.445 |
| 910B4 | 29 | 29 | 0 | 0 | 0 | 106.588 | 121.166 | 535.137 |

The 58 device results cover 29 distinct test IDs. On each chip these comprise 17 paged prefill cases, six prefix-cache contract cases, four KV write cases and two checkpoint-backed HTTP serving cases. The selection, collection log, verbose pytest log and JUnit test IDs agree exactly. Both runs exited 0 and reported one pytest warning about allocating a KV tensor in base format. Both serving modes completed the streaming and disconnect checks and logged zero active requests and zero used blocks at cleanup.

The JUnit suite time comes from the XML. The runner measured the pytest child process separately, including interpreter startup and shutdown. Full runner time also includes checkout, preflight, checkpoint hashing and collection. The two manifests record separate run intervals.

| Device | Test outcomes | Environment and timing | Other records |
| --- | --- | --- | --- |
| 910B3 | [JUnit](910B3/junit.xml) · [Pytest log](910B3/pytest.log) · [Summary](910B3/summary.json) | [Manifest](910B3/manifest.json) · [Device](910B3/device.json) | [Collection](910B3/collection.log) · [Node IDs](910B3/selected-nodeids.txt) · [HTTP serving](910B3/serving/) |
| 910B4 | [JUnit](910B4/junit.xml) · [Pytest log](910B4/pytest.log) · [Summary](910B4/summary.json) | [Manifest](910B4/manifest.json) · [Device](910B4/device.json) | [Collection](910B4/collection.log) · [Node IDs](910B4/selected-nodeids.txt) · [HTTP serving](910B4/serving/) |

Both manifests report CANN 9.0.0, PyTorch 2.9.0+cpu, torch_npu 2.9.0.post2, Python 3.11.15 and matmul HF32 disabled. The pytest logs report pytest 9.2.0. The checkpoint digests in both manifests match the pinned environment.

| Checkpoint file | SHA-256 |
| --- | --- |
| `model.safetensors` | `58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af` |
| `config.json` | `ce9cc13da41591b8b4deca053d7dfee06424c0228628ee862ea86d725bc163f3` |

The public copies remove the XML hostname, replace machine-local paths and network endpoints, and use consistent example IDs for HTTP completions within each device run. Test names, assertion outcomes, elapsed times, warnings, generated text and checkpoint digests are preserved. Each empty preflight log was also supplied by its runner. [Original archive and member SHA-256](source-sha256.csv) · [Published file checksums](../../manifests/SHA256SUMS)

The earlier Phase 2 suite failed the cache-off delayed-delivery assertion on both devices. Its test-only follow-up and the numerical DIAGNOSTIC records retain their original outcomes. [Historical suite and follow-up](../regression-summary.md)
