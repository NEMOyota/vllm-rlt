set -eu
r=$1
orig=/home/nemo/experiments/pr257-final.ml6Bng
h=$orig/runs/natural-tp4-B-sync-168-p8-o88-c8/b6c8ce38/data
cd "$r"
mkdir -p hist
ln -sfn "${h%/data}" hist/B
ln -sfn "$orig/runs/natural-tp4-C-sync-168-p8-o88-c8/42ca5a4b" hist/C
bash run-analysis.sh "$r" "$h"
for script in summarize audit_history;do
 docker run --rm --network none --user "$(id -u):$(id -g)" -v "$r:$r" -v "$orig:$orig:ro" --entrypoint python inkling-plugin:phase-b-53dstg "$r/$script.py" "$r" "$r/hist"
done
