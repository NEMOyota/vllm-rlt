#!/usr/bin/env bash
# Archive large local files separately from the review branch.
set -euo pipefail
cd "${1:?raw experiment root}"
[[ $(cat follow.exit) == 0 ]]
[[ $(cat seal.exit) == 0 ]]
tar -cf - runs long/runs out serving reservation-tp2.* | zstd -T2 -3 -o EXP-BMM-RAW.tar.zst.partial
zstd -t EXP-BMM-RAW.tar.zst.partial
mv EXP-BMM-RAW.tar.zst.partial EXP-BMM-RAW.tar.zst
sha256sum EXP-BMM-RAW.tar.zst EXP-BMM-REPORTS.tgz > ARCHIVE-SHA256SUMS
