"""Print the offline GLM-5.4 throughput plan without importing vLLM or touching NPUs.

Run this file directly for the matrix. The host launcher accepts --w-series
both, tp8 or dp4 with --sharegpt and --sharegpt-sha256. Each isolated engine
stays resident across the entire plan. Results are exploratory, not a serving
qualification. The official workloads follow RFCs #236 and #302.
"""

from __future__ import annotations

from dataclasses import dataclass

WARMUPS = 8
REPEATS = 3
CORPUS_SIZE = 256
# The validated DP4 smoke used 128 logical KV blocks on each of four replicas.
TOTAL_KV_BLOCKS = 4 * 128
W_JOBS = {"native_tp8": 1, "rlt_tp8": 1, "native_dp4": 4, "rlt_dp4": 4}
W_ROUNDS = {
    "w-both": tuple(W_JOBS),
    "w-tp8": ("native_tp8", "rlt_tp8"),
    "w-dp4": ("native_dp4", "rlt_dp4"),
}


@dataclass(frozen=True)
class Case:
    name: str
    width: int | None
    cap: int
    concurrency: int
    requests: int

    @property
    def key(self) -> str:
        return f"{self.name}-C{self.concurrency}-N{self.requests}"

    @property
    def ignore_eos(self) -> bool:
        return self.width is not None


# Every point is a separate measurement. The short saturation sweep reuses
# both endpoints from the required matrix without counting extra cases.
REQUIRED = (
    Case("W1", 128, 128, 1, 8),
    Case("W1", 128, 128, 1, 64),
    Case("W2", 128, 128, 32, 64),
    Case("W3", 4096, 128, 1, 8),
    Case("W3", 4096, 128, 1, 64),
    Case("W3", 4096, 128, 4, 8),
    Case("W3", 4096, 128, 16, 32),
    Case("W4", 4096, 128, 32, 64),
    Case("W5", 1024, 512, 8, 32),
    Case("W5", 1024, 512, 8, 64),
    Case("W6", None, 512, 8, 64),
    Case("W6", None, 512, 8, CORPUS_SIZE),
    Case("W7", None, 512, 32, 64),
    Case("W7", None, 512, 32, CORPUS_SIZE),
)
SWEEP = tuple(Case("sweep", 128, 128, c, 64) for c in (4, 8, 16))
CASES = (*REQUIRED, *SWEEP)
MAX_CONCURRENCY = max(c.concurrency for c in CASES)
MAX_MODEL_LEN = max((c.width or 0) + c.cap for c in CASES)


def engine_limits(dp: int) -> dict:
    # Keep 32 client slots and the same aggregate KV budget. W4 can queue
    # or preempt under pressure. Do not lower client concurrency to hide it.
    slots = MAX_CONCURRENCY // dp
    sizes = [2**i for i in range(slots.bit_length())]
    return dict(
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=slots,
        num_gpu_blocks_override=TOTAL_KV_BLOCKS // dp,
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY", decode_cudagraph_capture_request_sizes=sizes
        ),
    )


if __name__ == "__main__":
    print("Native vs RLT, full depth, EP8. TP8/DP1 then TP2/DP4, one load per arm.")
    print("Offline AsyncLLM, synchronous scheduling, eager prefill, FULL_DECODE_ONLY.")
    print("First human message per row in file order. Fixed lengths use cyclic token slices.")
    print(f"Per case per arm: {WARMUPS} unmeasured requests then {REPEATS} measured waves.")
    print("Case             Input   Cap   EOS")
    for case in CASES:
        stop = "ignore" if case.ignore_eos else "allow"
        print(f"{case.key:16} {case.width or 'var':>5} {case.cap:>5}   {stop}")
    print("B/A tok/s and A/B TTFT & TPOT p50,p95. Report each ratio against 0.95.")
    print("C32 gain candidates require higher throughput beyond observed spread and equal work.")
    print("Use --w-series both with one_pass_host.py. Set --sharegpt and --sharegpt-sha256.")
    print("Per-layout ratios compare software. DP4/TP8 compares layouts within each engine.")
