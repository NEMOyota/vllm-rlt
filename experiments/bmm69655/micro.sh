set -eu
for k in K3 K4; do python dispatch.py "$k"; done
for rnd in 0 1 2; do
 case $rnd in
 0) seq="K0 K1 K3 K4 K2-Lt";;
 1) seq="K2-Lt K4 K3 K1 K0";;
 2) seq="K1 K4 K0 K2-Lt K3";;
 esac
 for k in $seq;do python perf.py "$k" "$rnd"; done
done
