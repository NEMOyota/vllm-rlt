# Check the published data or repeat the run

## CPU-only verification

From the evidence branch checkout, use Python 3.12 with NumPy. The optional figure rebuild also needs Pillow and DejaVu Sans. Allow about 2 GiB of temporary space for trace extraction and recompression, plus RAM for the profiler JSON.

```bash
cd profiles/pr292-2bd0eb4
sha256sum --check --quiet SHA256SUMS.txt
python -B verify.py
```

[verify.py](verify.py) extracts [the request records](raw/review.tgz) and [service logs](raw/service-logs.tar.xz) together, verifies the inner manifest, and checks the browsable copies against the archive. It recomputes HTTP quantiles and rate from arrival events, validates token counts, identities and launch settings, and checks the per-rank traces and original logit-vector hash pairs. Keep Python assertions on.

To regenerate both figures and check the worker offsets, choose an empty output directory outside this checkout.

```bash
study=$PWD
scratch=$(mktemp -d)
python -B verify.py --timeline "$scratch/timeline.png"
cd "$scratch"
tar -xzf "$study/raw/review.tgz"
tar -xJf "$study/raw/service-logs.tar.xz"
sha256sum --check --quiet SHA256SUMS.txt
python -B out/offline/paired_chart.py out
ln -s "$study"/raw/{review.tgz,ops-A.tar.xz,ops-B.tar.xz} .
python -B "$study/rank-skew.py"
cmp rank-skew.csv "$study/rank-skew.csv"
```

The timeline rebuild reads the two [A](raw/ops-A.tar.xz) and two [B](raw/ops-B.tar.xz) rank traces, then compares every generated profile row with [profile.csv](out/profile.csv). Font and rasterizer versions can affect PNG bytes. Both figures and all 120 profile rows were reproduced from the published inputs before upload. The original JSON is losslessly recompressed. Each trace bundle includes hashes for the original gzip file and the decompressed trace. [rank-skew.py](rank-skew.py) pairs equal-name kernels in launch order and aligns worker events by step.

## GPU replay

A is [main at 22e334e](https://github.com/InferMatrixLab/vllm-rlt/commit/22e334ebfae753d77e1c81b03bc8cc7e4c4234ca). B is [PR #292 at 2bd0eb4](https://github.com/NEMOyota/vllm-rlt/commit/2bd0eb4fee4a6103b6cabc6aaabb42cf54fafcd5). The launcher checks both clean trees and hashes selected files from [vLLM 6b013f5](https://github.com/vllm-project/vllm/tree/6b013f57739fd3d7d3d009921b5391b27825cc49).

1. Use a dedicated, idle host with two NVLink-connected H100 SXMs. The measured host had both GPUs on NUMA node 1. Service CPU IDs were 52–83, the client used 98–102 and the passive observer used 103. The [driver](kit/driver.py) selects disjoint masks from the available topology and records them. Port 18829 must be free.
2. Supply the runtime on local SSD at `/opt/rlt-runtime`, including `scripts/bootstrap.sh`, `venv/bin/python` and `models/inkling-mini-varloop`. See [environment](out/environment.json), [runtime release pin](kit/restore.sh), [model configuration and tokenizer hashes](out/contract.json), and [startup snapshot](out/B1/startup.json). The runtime and model are external prerequisites. The recorded config/tokenizer digests do not identify an immutable upstream weight revision.
3. From this evidence directory, start a fresh run with the command below. It fetches the pinned trees from GitHub, checks the environment, runs four services, then starts separate diagnostic processes. The last process intentionally faults rank 1. This consumes both GPUs. Use a destination that does not yet exist.

```bash
bash kit/commands.sh /opt/ab292-repro
```

See [commands.sh](kit/commands.sh), [A1 launch](out/A1/command.json), [B1 launch](out/B1/command.json), [frozen prompt IDs](out/waves.json) and [driver log](out/driver.log). All four timed services omitted the executor override. The main comparison uses the same graph, seed, KV, scheduling and sampling settings for both trees.

## Measurement boundaries

- The first attempt had a JIT event in A1 Dynamic C128 and stopped at the B1 warmup limit. Its original plan and completed A1 are under `out/attempt-01/` in the archives. The following complete ABBA sequence used two warm sweeps, 18 additional C128 waves with six extra Mixed and Variable waves, then two consecutive clean all-shape sweeps. No flagged window was replaced.
- Streaming requests used frozen token IDs, greedy sampling, fixed output lengths and ignore-EOS. Only `out/{A1,B1,B2,A2}/formal/*.json` request records enter the HTTP metrics. The client divides emitted token count by first submit to last DONE. It computes TPOT between the first and last IDs and excludes grouped-ID streams only from per-token gaps. The driver records startup separately.
- The speed runs used a passive native KV gauge reader and idle-only allocator snapshots. KV occupancy excludes the null block. PyTorch peaks exclude some driver and library memory. The ops-only CPU/CUDA traces, counters, tensor comparisons and fault injection ran separately after A2. See [the measurement notes](kit/README.md) for interval clipping and event counts.
- Public copies replace instance and volume names, device UUIDs and private transport IPs with stable labels. Formal event records, token IDs, measured CSVs and raw trace JSON retain the original bytes. The private volume archive additionally preserves repeated warmup streams and individual NumPy logit dumps. [Original file hashes](raw/source-hashes.csv), [logit comparisons](out/logit-comparison.json) and [geometry](out/normalized-logit-geometry.csv) let readers check equality flags and inspect available deltas. Recomputing vector values requires the private arrays or another run.
