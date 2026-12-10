set -eu
r=$1;n=$2;a=$3;b=$4;name=$5
cd "$r";x=(runs/*/"$a"/data);y=(runs/*/"$b"/data)
docker run --rm --user "$(id -u):$(id -g)" --network none -v "$r:$r" -w "$r" --entrypoint python inkling-plugin:phase-b-53dstg assess.py "$r" "$n" "${x[0]}" "${y[0]}" "export/tp$n-sync-100/$name"
