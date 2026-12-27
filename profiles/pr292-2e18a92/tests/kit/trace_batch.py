"""Compare diagnostic traces on common scales. Compact tracks permit offline re-rendering."""
from pathlib import Path
import gc,sys,json,gzip,traceback
from trace292 import summarize,plot,csvwrite
def prepare(d,dest,keep=True):
    dest.mkdir(parents=True,exist_ok=True)
    target=dest/(d.name+'.json.gz')
    if not target.exists():
        t=summarize(d)
        with gzip.open(target,'wt',compresslevel=3) as f:json.dump(t,f,separators=(',',':'))
        (dest/(d.name+'-stats.json')).write_text(json.dumps({k:v for k,v in t.items() if k!='tracks'},indent=1))
        print(d.name,'wall',round(t['wall'],2),'first sample',round(t['split'],2),'ms')
        del t;gc.collect()
    if not keep:return
    with gzip.open(target,'rt') as f:t=json.load(f)
    t['meta']={int(k):v for k,v in t['meta'].items()}
    return t
def compare(base,dest,pairs):
    drawings=0
    for l,r in pairs:
        a,b=[prepare(base/key,dest) for key in (l,r)]
        result=dest/(l+'-vs-'+r)
        csvwrite(result.with_suffix('.csv'),[dict(left=l,right=r,phase=x['phase'],ranks=x['ranks'],metric=k,left_value=v,right_value=y[k],right_minus_left=y[k]-v)
            for x,y in zip(a['rows'],b['rows']) for k,v in x.items() if k not in ('phase','ranks')])
        try:
            plot(a,b,result.with_suffix('.png'));drawings+=1
        except (ImportError,OSError,TypeError):traceback.print_exc()
    print('Rendered',drawings,'of',len(pairs))
if __name__=='__main__':
    compare(Path(sys.argv[1]),Path(sys.argv[2]),[s.split(':') for s in sys.argv[3:]])

