#!/usr/bin/env bash
# From the unpacked archive root, run bash kit/commands.sh /opt/ab292-repro.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
dest=$1
test ! -e "$dest"
mkdir -p "$dest"/{out,sources}
cp -r "$here" "$dest/kit"
cd "$dest"
if [[ -f "$here/../source.pack" ]]; then
  bash kit/checkout.sh "$dest/sources" "$here/../source.pack" >out/git.log
else
  git init -q --bare sources/repo.git
  git -C sources/repo.git fetch https://github.com/InferMatrixLab/vllm-rlt.git 22e334ebfae753d77e1c81b03bc8cc7e4c4234ca 2bd0eb4fee4a6103b6cabc6aaabb42cf54fafcd5
  git -C sources/repo.git worktree add -q --detach ../A 22e334ebfae753d77e1c81b03bc8cc7e4c4234ca
  git -C sources/repo.git worktree add -q --detach ../B 2bd0eb4fee4a6103b6cabc6aaabb42cf54fafcd5
fi
bash kit/run.sh
