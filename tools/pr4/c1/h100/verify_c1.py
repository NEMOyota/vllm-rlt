"""Verify archived hash, shape, rank and timing evidence before releasing the pod."""
import hashlib
import json
import sys
from pathlib import Path

from c1 import ARMS, KEYS, MODES, jobs, options, read, rt, s, write


def verify(root):
    stats=[]
    for c in jobs():
        folder=root/c['label']
        assert read(folder/'status.json')['exit']==0
        assert read(folder/'config.json')==c
        assert s.resources(c,folder)['reported_kv_tokens']==[13919]
        if not c['trace_c1']:
            args=read(folder/'command.json')
            assert args[1:-1]==read(rt.ROOT/'plans'/f"main-{c['arm']}.json")[1:-1]
            assert '--profiler-config' not in args
        else:
            assert '--profiler-config' in read(folder/'command.json')
        for key in KEYS:
            frozen=read(root/'frozen'/(key+'.json'))
            if not c['trace_c1']:
                for i in (1,2,3):
                    loc=folder/f'{key}-r{i}'
                    ev=read(loc/'evidence.json')
                    result=read(loc/'bench.json')
                    assert ev['file_sha']==hashlib.sha256((loc/'bench.json').read_bytes()).hexdigest()
                    assert ev['input_sha']==frozen['digest']==s.INPUTS[key]['sha256']
                    assert ev['failed']==0 and not ev['invalid'] and result['completed']==8
                    assert result['input_lens']==s.INPUTS[key]['input_lens']
                    assert result['output_lens']==[128]*8
                    stats.append(dict(workload=key,arm=c['arm'],rep=i,output_tps=result['output_throughput'],
                                      ttft50=result['p50_ttft_ms'],ttft95=result['p95_ttft_ms'],
                                      tpot50=result['p50_tpot_ms'],tpot95=result['p95_tpot_ms'],
                                      itl95=result['p95_itl_ms'],e2e95=result['p95_e2el_ms']))
            else:
                for mode in MODES:
                    path=folder/(key[:2]+mode)
                    cap=read(path/'context.json')
                    assert cap['mode']==mode and cap['key']==key and cap['arm']==c['arm']
                    assert read(path/'start.json')['profiler_kwargs']==options(mode)
                    r=read(path/'request.json')
                    assert r['request']['prompt']==frozen['prompt'] and r['usage']['completion_tokens']==128
                    assert r['usage']['prompt_tokens']==len(frozen['ids'])
                    d=read(path/'passed.json')
                    assert d['steps']==(640 if key.startswith('W1') else 675)
                    assert sorted(z['rank'] for z in d['ranks'])==[0,1]
                    for z in d['ranks']:
                        assert (path/z['file']).stat().st_size==z['size']
    assert len(stats)==12 and len(list(root.glob('audit-*/*/*.pt.trace.json.gz')))==16
    return stats


if __name__=='__main__':
    root=Path(sys.argv[1])
    rows=verify(root)
    s.table(root/'windows.csv',rows)
    print('PASS 12 unprofiled windows, 96 requests, 8 paired captures, 16 worker traces.')
