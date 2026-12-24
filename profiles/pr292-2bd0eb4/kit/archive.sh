#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
id=$1
[[ $id =~ ^[a-z0-9]+$ ]]
test -f out/complete && test -s out/verification.json && test -s out/timeline.png
nvidia-smi --query-compute-apps=pid --format=csv,noheader >out/remaining.txt
test ! -s out/remaining.txt
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv >out/end-gpus.csv
test -z "$(git -C sources/A status --porcelain)"
test -z "$(git -C sources/B status --porcelain)"
stamp=PR292-ABBA-2bd0eb4-$id
vol=/workspace/results/$stamp
mkdir -p /workspace/results
mkdir "$vol"
find out kit -name '__pycache__' -prune -o -type f -print0 | sort -z |xargs -0 sha256sum > SHA256SUMS.txt
sha256sum -c --quiet SHA256SUMS.txt
tar -czf "$stamp.tgz" --exclude='__pycache__' kit out SHA256SUMS.txt
sha256sum "$stamp.tgz" >"$stamp.tgz.sha256"
cp "$stamp.tgz" "$stamp.tgz.sha256" "$vol"
( cd "$vol"; sha256sum -c "$stamp.tgz.sha256" > VERIFIED.txt )
mkdir "$vol/review"
cp out/{setup,environment,contract,tokens,tensor-checks,logit-comparison,verification}.json out/{profile,pairs,windows,resources}.csv out/timeline.png SHA256SUMS.txt "$vol/review/"
mkdir -p quick
cp -r kit quick/
cp SHA256SUMS.txt quick/
( cd out; find . -type f ! -path "*/profile/*.gz" ! -path "*/logits/*.npy" ! -path "*/prom/*" ! -path "*/warm-*/*" ! -name '*.prom' ! -name '*.log' -print0 |tar --null -T - -cf - ) | (mkdir quick/out;cd quick/out;tar xf -)
tar czf review.tgz -C quick .
sha256sum review.tgz >review.tgz.sha256
cp review.tgz* "$vol/"
( cd "$vol"; sha256sum -c review.tgz.sha256 >> VERIFIED.txt )
cat "$vol/VERIFIED.txt"
du -h "$stamp.tgz" review.tgz
echo "$vol"
cat "$stamp.tgz.sha256"
touch ARCHIVE_OK
