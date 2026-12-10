# SM86 operator performance

Each of three rounds ran in its own process per implementation. Order changed across rounds. Each round measured 20 regular and irregular widths in eager and CUDA Graph modes, with 30 warmups and 51 CUDA-event samples. The queued series enqueues a GPU delay before the event pairs to keep Python dispatch from starving an idle device. The separate preliminary unqueued per-call series remains in the raw archive. See operator-performance.csv for medians, P95, cold first-call time (including any JIT/cache lookup), capture-call time, allocation high-water increment, and the captured Triton launch configuration. First-call measurements are process-local and may use disk caches. The increment includes output allocation. GPU clocks were not locked. An existing service held GPU memory at the time of the isolated operator tests.

At M=6 the K4 launch uses two CTAs with tiles 16×32×64, four warps, four stages and 18,432 bytes of shared memory. K3 uses one CTA with tiles 128×128×64, eight warps, three stages and 65,536 bytes. The CUDA profiler recorded one kernel launch for each measured M=6 operator. At M=128 K4 retains only two CTAs for the B=1 case. That small grid is a possible limitation. Hardware occupancy, tensor core utilization and DRAM/L2 throughput are unavailable: the separate Nsight Compute run stopped with ERR_NVGPUCTRPERM.

| M | Native K0 | K1 | K2-Lt | Old BI K3 | New BI K4 |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.12 | 5.12 | 5.12 | 87.04 | 13.31 |
| 6 | 22.53 | 22.53 | 25.60 | 87.04 | 13.31 |
| 8 | 6.14 | 6.14 | 25.60 | 87.04 | 13.31 |
| 64 | 7.17 | 7.17 | 41.98 | 87.04 | 20.48 |
| 128 | 7.17 | 7.17 | 41.98 | 88.06 | 33.79 |

Values are microseconds, the median of three round medians for CUDA Graph replay. K4 is 1.69× faster than native at M=6 and takes 2.17× as long at M=8. Its median stays at 13.31 μs across 6→8. K4 is 6.54× faster than K3 at these two widths. The results cannot by themselves establish serving throughput.
