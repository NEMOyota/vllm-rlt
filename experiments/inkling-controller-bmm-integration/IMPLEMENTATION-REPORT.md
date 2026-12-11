# Implementation

The feature is independently reviewable at 377bf408. Its production tree is unchanged since bfa6caf. The configuration key is rlt_inkling_batch_invariant_bmm. Only explicit true selects the plugin-local implementation. The runner verifies opt-in prerequisites before model execution. ModelState then configures the loaded message-controller layer instances before capture. No parameter, state-dict key, model registry entry, vLLM installation, scheduler or collective is replaced.

The implementation preserves native RMS normalization, projection aliases and direct FP32 output from the up projection. The model-state binder validates all layers before binding the first one. Tests include a second untouched instance and rejection of an existing override. See DESIGN.md for the upstream replacement plan and SOURCE-AUDIT.md for the pin.

## Draft purpose and test plan

Add an opt-in batch-invariant BF16 down projection for Inkling message controllers. The TP padding investigation in #257 isolated a pre-existing shape-dependent BMM. This patch integrates the vLLM #69655 kernel into Plugin2 at model-state initialization. It leaves the native controller active by default and makes no full-model determinism guarantee.

Review configuration rejection, weight alias preservation and isolation with the CPU suite. On SM86 inspect the archived TP2 tensors in eager and graph replay, then compare fixed-history and free-generation waves. Keep the historical integration, native down projection and new integration separate in serving comparisons. SM90 end-to-end numbers from the previous experiment qualify the historical integration only.
