# H100 TP4 targeted follow-up

[Paired changes](paired.csv) · [Window data](c128-windows.csv) · [Medians](medians.csv) · [Startup](startup.csv) · [Run counts](verification.json)

The combined tree used a separate experimental Attention warmup overlay from `d64a1df7cd367862eab7927059a9e4e7ef1e66c3` relative to `ceeaf2d`. The BMM feature branch excludes that overlay. The retest covered ten services and 180 windows, including 60 target windows, 7,680 requests, 152,700 output tokens and zero failures.

The fixed-KV BI BMM comparison used the same Attention warmup in both arms. The two paired changes in the original workload order were +10.7% and −0.2%. Three additional rounds per service gave +1.7% and −4.2%. The 90% runs held BI BMM on and varied Attention warmup. These comparisons remain separate from the original matrix.

[Cache events](cache-events.csv), [incident timing](incident.json) and [earlier gaps](historical-gaps.csv) record a relative-attention key written during long output gaps, including earlier runs with BI BMM disabled and with unmodified Plugin2. A file timestamp alone cannot determine the duration or cause of a stall.

For the original standalone measurements, [all twelve windows](../h100/standalone-c128.csv) remain available. The [cache inventory](../h100/gap-artifacts.csv) was unavailable for the standalone series. [Compiler diagnostics](../h100/separate-diagnostic-overlap.csv) used different service launches despite matching window labels. They cannot identify which kernels compiled during the original standalone measurements.
