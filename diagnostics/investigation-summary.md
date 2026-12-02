# Follow-up investigations

| Historical finding | Follow-up evidence | Coverage |
| --- | --- | --- |
| Regression, delayed host delivery | [Step trace and corrected assertion](regression-assertion.md) | Original NPU suites FAIL on B3/B4. Corrected test passed on B3. |
| W4 cache off | [FIA toggle and independent reference](cache-off-fia.md) | B3 target 6. B4 has an additional target-14 flip without its own replay. |
| Prefix HIT | [Mixed batch and BF16 projection](mixed-batch-shape.md) and [two single-request hits](prefix-hit-fia.md) | Three B3 fixtures sampled; nine other exceptional case/seed inputs lack a case-specific replay here. |
| Generated KV across turns | [Lifetime checks, controls and replay](generated-kv-numerics.md) | Short and long B3 follow-ups; long-dialogue causal attribution remains open. |

The original 74 diagnostic comparisons are 34 numerical, 32 performance and eight dialogue pairs. Four supplementary W2 B/D pairs also diverged. [All exceptional pairs](exceptional-pairs.csv) · [Individual differing requests and complete token histories](exceptional-requests.csv) · [Phase 2 scenarios](../numerical/exceptional-cases.csv). Specialist reports and the structured Phase 2 outputs are available here. The standalone tensors and original trace bundles for later replays are not part of the supplied dataset.
