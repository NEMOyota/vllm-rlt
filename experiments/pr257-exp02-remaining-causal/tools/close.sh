set -eu
r=$1;n=$2;cd "$r"
orig=/home/nemo/experiments/pr257-final.ml6Bng
python3 finalpairs.py "$r" "$n"
python3 upstream_pairs.py "$r" "$n"
python3 prepare-reports.py "$r" "$n" >/dev/null
for script in compact hash-recovery confirm-history;do
 docker run --rm --user "$(id -u):$(id -g)" -v "$r:$r" -v "$orig:$orig:ro" -w "$r" --network none --entrypoint python inkling-plugin:phase-b-53dstg "$script.py" "$r" "$n"
done
python3 qualify.py "$r" "$n"
tar czf "TP$n-RAW-FIRST-OPERATOR.tgz" "raw-tp$n"
