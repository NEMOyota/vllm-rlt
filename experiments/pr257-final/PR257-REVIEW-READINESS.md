# Review readiness

**Hold Ready for Review.** The PR still points to 74cbb736, while the tests target 8388958. The qualification predicate on the public head rejects the tested model with the default runtime speculation setting. Apply the isolated eligibility correction when the maintainer is ready. This branch contains experimental tooling and results only.

At the inspected upstream Plugin2 revision 7085121b, a trial Git merge of the frozen production candidate conflicts in `vllm_rlt/worker/cuda_graph.py`. Review graph preparation, borrowed bindings, rank agreement and failure propagation when resolving it. Revalidate the affected paths on the resulting tree.

The outstanding hardware and attribution gates are listed in QUALIFICATION-MATRIX.csv. H100 TP2's earlier six successful numerical configurations cannot establish H100 TP4 numerical equivalence, receipt ordering or actual fail-stop. Keep the padding flag opt-in and keep all strict free-generation mismatches visible.

Actual NCCL fail-stop and recovery are now verified at TP2 and TP4 on RTX. The TP2 tight sync mismatch survives matching the current decode step after an earlier physical-width change. A matched upstream state trajectory is still required for causal attribution. All four historical free-generation criteria remain open on the final candidate. The separate matched forensic controls must retain their own scope.
