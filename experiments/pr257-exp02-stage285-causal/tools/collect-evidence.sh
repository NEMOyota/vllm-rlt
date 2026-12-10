set -eu
r=$1;cd "$r"
bash analyze-all.sh "$r"
python3 consolidate.py "$r"
python3 attempts.py "$r"
for x in metadata validate_old;do
 docker run --rm --network none --user "$(id -u):$(id -g)" -v "$r:$r" --entrypoint python inkling-plugin:phase-b-53dstg "$r/$x.py" "$r"
done
mkdir -p analysis/collectives analysis/reservations
for d in collective.?????? collective-one-channel.??????;do
 mkdir -p "analysis/collectives/$d";cp "$d"/collective-*.json "analysis/collectives/$d/"
 sed -n '/AllReduce: /p' "$d/replay.log" |sed 's/.*AllReduce:/AllReduce:/' |sort -u >"analysis/collectives/$d/dispatch.txt"
done
for d in reservation-*;do
 mkdir -p "analysis/reservations/$d"
 for file in sequence cases.exit restore.rc restored-32769.json restored-32777.json;do
    if test -f "$d/$file";then cp "$d/$file" "analysis/reservations/$d/";fi
 done
done
