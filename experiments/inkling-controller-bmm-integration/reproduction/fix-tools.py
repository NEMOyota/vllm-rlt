from pathlib import Path
for d in (Path("tools"),Path("stage/tools")):
 p=d/'lifecycle_probe.py';s=p.read_text().replace('def _release_finished_request(self, state):','def _release_finished_request(self, state, *, was_admitted):').replace('super()._release_finished_request(state)','super()._release_finished_request(state, was_admitted=was_admitted)');p.write_text(s)
 p=d/'gpu_case.py';s=p.read_text().replace('}.get(args.arm, "8388958292cc0fad05e630ef9bfb8dc3550108a2"),','}.get(args.arm, os.environ["BI_REV"]),');p.write_text(s)
p=Path("tools/gpu_client.py");s=p.read_text().replace('if kind == "forced":','''if os.environ["BI_SRC"].endswith("/standalone"):
    write("concurrent",wave("natural",8,8,88))
    from state_wave import fixed
    namespace["rpc"]=lambda *_:None
    write("fixed",fixed(namespace,"Recovery",8,[8]*8,[88]*8))
elif kind == "forced":''');p.write_text(s)
p=Path('model.sh');s=p.read_text().replace('bash micro-integration.sh >micro.log 2>&1','').replace(' export BI_SRC="$root/$variant"',' export BI_SRC="$root/$variant"\n export BI_REV=$(cat "$variant.rev")')
s=s+'''
export BI_SRC="$root/combined" BI_REV=$(cat combined.rev)
for flag in 0 1; do
  for arm in B C;do
   export TRACE_LAYER=1 DEEP=1 RUN_BI=$flag FOCUS_START=36 FOCUS_END=38
   python3 stage/tools/gpu_case.py natural "$arm" --sync --blocks 100 --prompt-length 8 --output-length 88 --live 8 --root "$root/stage" --model "$model" --image inkling-plugin:phase-b-53dstg --devices "$devices" >>"$log/stage.log" 2>&1
  done
done
bash run-perf.sh "$root" >"$root/perf.log" 2>&1
'''
Path('full-run.sh').write_text(s)
