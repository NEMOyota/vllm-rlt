"""Client effects only. A response rank cannot be used as an engine admission timestamp."""
from pathlib import Path
import csv,sys,statistics as st
from collect import read,save,quant
def run(root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    for f in sorted(root.glob('*/formal-*/Mixed-C8.json')):
        con=read(f.parents[1]/'contract.json')
        j=read(f); raw=j['raw']
        if len(raw)!=8 or any('error' in r for r in raw):continue
        by_req=sorted(raw,key=lambda r:r['start'])
        by_tok=sorted(raw,key=lambda r:r['events'][0][0])
        first={x['index']:(x['events'][0][0]-x['start'])/1e6 for x in raw}
        totals={x['index']:(x['end']-x['start'])/1e6 for x in raw}
        row=dict(job=con['name'],arm=con['arm'],work=f.stem,grid=con['grid'],stage=j['stage'],jit=len(read(f.with_name('Mixed-C8-drain.json'))['jit']),
          ttft=st.median(first.values()),tps=j['http']['output_tps'],start_gap_ms=(by_req[-1]['start']-by_req[0]['start'])/1e6,
          http_start_order=' '.join(str(x['index']) for x in by_req),response_order=' '.join(str(x['index']) for x in by_tok),
          first_four_prompt_tokens=sum(x['prompt'] for x in by_tok[:4]),
          small_ttft=st.median([first[x['index']] for x in raw if x['prompt']<=511]),
          large_ttft=st.median([first[x['index']] for x in raw if x['prompt']>=512]),
          small_e2e=st.median([totals[x['index']] for x in raw if x['prompt']<=511]),
          first_four_short=sum(x['prompt']<=511 for x in by_tok[:4]))
        row.update({f"p{x['prompt']}":first[x['index']] for x in raw})
        rows.append(row)
    save(dest/'mixed-http.csv',rows)
    for g in sorted({r['grid'] for r in rows}):
        pool=[r for r in rows if r['grid']==g]
        valid=[r for r in pool if r['jit']==0]
        for label,group in [('all',pool),('clean-only diagnostic',valid)]:
            for i in range(5):
                v=[r['ttft'] for r in group if r['first_four_short']==i]
                if v:print(g,label,i,'short responses among first four, n',len(v),'TTFT median ms',round(st.median(v),2))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))

