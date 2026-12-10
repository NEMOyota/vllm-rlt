# Run after the first reservation has restored the original TP2 endpoint.
set -eu
r=$1
cd "$r"
until [[ -e model.exit ]];do sleep 5;done
[[ $(cat model.exit) == 0 ]]
mkdir long
cp -a tools long/
for f in src cache kernel-cache loop.py;do ln -s "$r/$f" "long/$f";done
cp /home/nemo/experiments/pr257-final.ml6Bng/tools/gpu_client.py long/tools/gpu_client.py
sed '/^export TRACE_LAYER=1/,$d' model.sh > more.sh
cat >>more.sh <<'EXTRA'
export TRACE_LAYER=0 DEEP=0
for flag in 0 1;do
 export RLT_EXPERIMENT_BMM69655=$flag
 for arm in B C;do
  python3 "$root/long/tools/gpu_case.py" natural "$arm" --sync --blocks 100 --prompt-length 8 --output-length 88 --live 8 --root "$root/long" --model "$model" --image inkling-plugin:phase-b-53dstg --devices "$devices"
 done
done
bash "$root/serving.sh" "$root"
EXTRA
bash more.sh "$r" 2 bmm
