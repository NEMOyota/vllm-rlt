#!/bin/bash
set -euo pipefail
umask 077
here=$PWD
out=$1
vol=$2
arm=$3
[[ "$arm" =~ ^([a-zA-Z0-9]+)$ ]]
mkdir -p "$vol/parts" "$out/archives"
to="$out/archives/$arm"
if test -f "$vol/parts/$arm.ok";then exit;fi
if [[ $arm == base ]];then
    paths=(kit.tgz start.unix)
elif [[ $arm == close ]];then
    paths=(exit.rc end.unix gpu-end.csv processes.txt)
    for x in session.log restore.log ssd.unix storage.log runs/environment.json runs/topology.txt;do
        if [[ -f "$out/$x" ]];then paths+=("$x");fi
    done
else
    paths=("runs/$arm")
fi
test ! -f "$to.tgz" || { echo "$arm already written, copying only"; }
if ! test -f "$to.tgz";then
    cd "$out"
    find "${paths[@]}" -type f -print0 | sort -z | xargs -0 sha256sum >"archives/$arm.SHA256SUMS"
    tar -cf - "${paths[@]}" "archives/$arm.SHA256SUMS" |gzip -1 >"$to.tgz.tmp"
    mv "$to.tgz.tmp" "$to.tgz"
fi
cd "$out/archives"
sha256sum "$arm.tgz" >"$arm.tgz.sha256"
cp "$arm.tgz" "$arm.tgz.sha256" "$vol/parts/"
cd "$vol/parts"
sha256sum -c "$arm.tgz.sha256" >"$arm.ok"
echo "CHECKPOINT $arm $(du -h "$to.tgz" |cut -f1)"
