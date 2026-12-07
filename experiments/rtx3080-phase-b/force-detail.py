def force_detail():
    tp=int(arm[1]);ref=Path(f't{tp}forced/preempt_test.jsonl')
    prior=[json.loads(l) for l in ref.read_text().splitlines()]
    for temp in (0,.85):
        refrow=next(x for x in prior if x['mode']=='C' and x['temp']==temp)
        hist=refrow['reference']+[refrow['reference'][0]]
        for shape in ('early','matched','physical','plain'):
            setup_mode('A' if shape=='plain' else 'C')
            for pre in (False,True):
                label=f'{int(temp*100)}-{shape}-'+('resume' if pre else 'uninterrupted')
                tag=('preempttest' if pre else 'control')+label.replace('-','')+'probe'
                control('history_probe',label,hist)
                try:
                    def reqrow(j):
                        n=96 if j<3 or shape=='physical' else 7 if shape=='matched' else 1
                        return complete(tag,j,prompt(j,64),n,2411+j,temp)
                    received=group(reqrow,4)
                    matches=[ids==hist[j][:len(ids)] for j,ids in enumerate(received)]
                    write('history_outputs',dict(label=label,forced_ids_matched=matches,ids=received))
                    assert all(matches)
                finally:control('history_probe','off')
force_detail()
