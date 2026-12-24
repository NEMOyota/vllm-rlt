#!/bin/bash
set -euo pipefail
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
cd "$1"
A=22e334ebfae753d77e1c81b03bc8cc7e4c4234ca
B=2bd0eb4fee4a6103b6cabc6aaabb42cf54fafcd5
test ! -e repo.git
git init -q --bare repo.git
git -C repo.git index-pack --stdin <"$2"
echo "$A" >repo.git/shallow
git -C repo.git update-ref refs/heads/base "$A"
git -C repo.git update-ref refs/heads/head292 "$B"
git -C repo.git symbolic-ref HEAD refs/heads/head292
git -C repo.git fsck --full --no-dangling
git -C repo.git worktree add --quiet --detach ../A "$A"
git -C repo.git worktree add --quiet --detach ../B "$B"
git -C B log -4 --format='%H %s'
git -C B diff --stat "$A" "$B"
for s in A B; do test -z "$(git -C "$s" status --porcelain --untracked-files=all)"; done
