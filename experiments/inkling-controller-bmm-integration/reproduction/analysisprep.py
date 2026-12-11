from pathlib import Path
p=Path('compare_model.py')
s=p.read_text()
i=s.index('        args=read(p); flag=');j=s.index("        arm=",i)
s=s[:i]+'''        args=read(p)
        if not any(v.endswith('/combined:/src:ro') for v in args):continue
        config=json.loads(args[args.index("--additional-config")+1]) if "--additional-config" in args else {}
        flag=str(int(config.get("rlt_inkling_batch_invariant_bmm",False)))
'''+s[j:]
s=s.replace("[('stage',root,fixed_pair),('free',root/'long',long_pair)]","[('stage',root/'stage',fixed_pair),('free',root,long_pair)]")
p.write_text(s)
p=Path('state_compare.py');p.write_text(p.read_text().replace('r / "long"','r').replace('r / "long/tools"','r/"tools"'))
