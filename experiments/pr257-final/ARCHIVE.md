# Qualification archive

Full RTX attempts, including failed starts, are on nemo-server under `/home/nemo/experiments/pr257-final.ml6Bng/`. The `runs/` directories contain the original requests, inputs, state arrays, full-vocabulary logits, rank traces, engine logs and configuration records. The `fail-stop.*/` directories contain the fault and restart records. The `reservation-*/` directories retain the drain, service and restoration evidence.

The compact release contains EXP01 through EXP07, a per-attempt raw-file hash inventory, comparisons, and CPU logs. Its EXPXX stdout.log/stderr.log are from verifying the source logs; the GPU worker's original engine.log captured both streams. H100 entries are execution plans with outstanding hardware assertions. The RTX traces and CPU runs are the sources of this run's measurements.

Verify the downloaded archive and its inner manifest in a fresh directory.

```bash
sha256sum -c PR257-FINAL-EVIDENCE.tgz.sha256
tar xzf PR257-FINAL-EVIDENCE.tgz
(cd evidence && sha256sum --check --quiet SHA256SUMS)
```

## Verified release

Download [PR257-FINAL-EVIDENCE.tgz](download/PR257-FINAL-EVIDENCE.tgz) and [its SHA-256](download/PR257-FINAL-EVIDENCE.tgz.sha256). The server copy is `nemo-server:/home/nemo/experiments/pr257-final.ml6Bng/release.h8E3ep/PR257-FINAL-EVIDENCE.tgz`.

Archive SHA-256: `6bf00f7c89a696a02d70e1f41b4dddddebbf96e1bbbf5076f0b328c0731aea6e`. All 583 compact evidence files passed the inner checksum check both on the server and after transfer. The index lists 61 ordinary GPU service attempts; the two independent fail-stop captures have their own EXP04 index. CPU regression logs are included. The 11 GiB RTX run tree with tensor dumps remains on nemo-server.

At 17:18 Beijing time both original services returned HTTP 200 for health and a two-token completion. Docker reassigned the native service's loopback binding to 32967 on restart. Port 32769 remains reachable through the retained local restoration relays. The plugin endpoint binds directly to 32777.
