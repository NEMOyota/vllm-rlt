# Final targeted Ascend regression

Run once in each existing Ascend container using the Python environment and real Ouro-1.4B checkpoint from acceptance. Each host uses one allocated physical NPU. Both hosts can run at the same time. The runner creates a clean detached checkout of `145e71fdae0d156712cbac1233d0b6feceec83fa` and verifies the complete tree `2b875dc5ab18b28e55c1b1c495c0457bf77d9b2d`. It reads the [frozen collection](https://github.com/NEMOyota/vllm-rlt/blob/00340f2168df8804836d0477bd70a9828c7e5f5c/regression/selected-npu-tests.txt) by digest, selects the 29 exact node IDs, and checks the server's actual collection against that list.

Set `CARD` to the assigned physical card and `VLLM_RLT_OURO_CHECKPOINT` to the local weight directory. Use an absolute, writable output parent.

```bash
# B3 container
python regression/run_final_ascend.py --device 910B3 --card "${CARD:?set the assigned card}" \
  --checkpoint "${VLLM_RLT_OURO_CHECKPOINT:?set the local checkpoint}" \
  --out /workspace/final-npu-regression
```

```bash
# B4 container
python regression/run_final_ascend.py --device 910B4 --card "${CARD:?set the assigned card}" \
  --checkpoint "${VLLM_RLT_OURO_CHECKPOINT:?set the local checkpoint}" \
  --out /workspace/final-npu-regression
```

For an offline container, copy the runner and its sibling `selected-npu-tests.txt` together and add `--repo /path/to/local/vllm-rlt` pointing to a Git repository containing the pinned PR commit. In standalone mode the runner can also download the original list from its pinned raw GitHub URL. The runtime checkout is temporary and the results persist under `--out/910B3` or `--out/910B4`. An existing device result directory is protected from overwrite.

The runner checks the actual chip model, one-device visibility, hardware mapping to logical `npu:0`, both checkpoint SHA-256 values and the inherited matmul HF32 setting. The probe runs in a fresh Python process with the pytest environment. A mismatch in the expected device, weights or disabled matmul HF32 setting stops the run at preflight. The manifest records the software versions for comparison with CANN 9.0.0, torch 2.9.0+cpu and torch_npu 2.9.0.post2. Each test and its serving subprocess inherit the checkout and environment. The runner leaves the framework's precision settings intact.

Return the entire device result directory through the established channel. It contains the manifest, selected IDs, collection and pytest logs, JUnit XML, summary, device probe and the two HTTP serving output directories. Keep all files from an interrupted or failing run. If preflight stops before pytest, only the available files are written. The summary leaves unobserved counts null. The runner records pytest's exit code separately from its own status. A PASS requires all 29 named cases to pass and a clean checkout. A skip prevents acceptance. Timing in the summary distinguishes pytest duration from total elapsed time including checkout and checkpoint verification.

Keep the original logs and JUnit for diagnosis. They can contain local paths, identifiers and loopback endpoints. Public evidence is prepared after the two real runs have been reviewed.
