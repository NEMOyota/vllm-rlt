# Async cancellation leaves one request-local output reservation

On RTX TP2, the dense exact control and the sparse padded candidate reached the same five-row submission boundary. In each case the scheduler accepted the abort before the receipt, produced no subsequent delivered token for the victim, and removed the request after inflight reached zero. All 12 request-owned KV groups were empty on removal. The new wave actually reused the victim slot on both ranks. Greedy survivors and replacements agreed. The 8,064 post-reuse fixed-history arrays on each rank matched across arms.

Both trials observed one outstanding output placeholder on the removed request object. This fails the explicit zero-placeholder requirement. The traces show request-local accounting and successful KV/Scheduler cleanup. They provide no evidence that a live KV page, subsequent request, or executor retained the counter.

At frozen revision 8388958, async_scheduler.py:45 increments the counter for a sampling span. scheduler.py:1145 consumes a receipt and checks whether the request has already finished. For an aborted request the early release and continue skip the normal token-commit path at scheduler.py:1265, which calls the resolver. The normal path in async_scheduler.py:67 decrements the counter. The existing upstream-style CPU test checks zero on the non-abort branch only.

With the pinned CPU environment, run:

```bash
python -m pytest -p tests.plugin.conftest -q experiments/pr257-final/placeholder_reproducer.py
```

The ordinary completion control passes. The aborted sampling receipt gives 1 instead of 0 after both request and page ownership are gone. The exception is the final reservation assertion. The raw output is in the CPU evidence archive. A minimal independent change to consider is retiring each discarded sampling reservation once when its terminal receipt is consumed. Verify cancellation, stop, speculative and non-sampling receipts to avoid double-decrement or token delivery. The experimental branch retains the frozen production behavior.
