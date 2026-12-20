"""CPU-only protocol validation, with no imports of a serving engine."""
import json,threading, tempfile
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import series as s
class Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        obj=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert obj['request_id']==self.headers['X-Request-Id']
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream")
        self.end_headers()
        for ids in [[1],[2],[3,4]] if obj['request_id'].endswith("000") else [[i] for i in range(4)]:
            self.wfile.write(b'data: '+json.dumps(dict(choices=[dict(token_ids=ids)])).encode()+b'\n\n')
        self.wfile.write(b'data: [DONE]\n\n')
    def log_message(self,*a): pass
plan=s.dry()
jobs=list(s.jobs())
assert len(jobs)==21 and plan['formal']==330 and sum(len(d['names']) for d in jobs if d['profile']=='performance')==68
assert all(len(w['jobs'])==w['concurrency'] for arr in s.WAVES.values() for w in arr if w['kind'] in ('barrier','arrival'))
assert all(all(j['ignore_eos'] for j in w['jobs']) for arr in s.WAVES.values() for w in arr)
assert len({s.sha(s.wave('CB8',r)) for r in (0,1,2)})==1
assert [s.rt.source_kind(c) for c in jobs[:5]]==['native','combo','stack','stack','stack']
assert not any('VLLM_SERVER_DEV_MODE' in s.rt.command(c,1) for c in jobs)
server=ThreadingHTTPServer(('127.0.0.1',0),Stub)
threading.Thread(target=server.serve_forever,daemon=True).start()
try:
    for k in ['closed','arrival','barrier']:
        w=dict(kind=k,concurrency=3,offsets_ns=[0,1000000,2000000],jobs=[dict(prompt=[42],ignore_eos=True,max_tokens=4)]*3)
        s.WAVES['test']=[w]
        raw=s.runwave('http://127.0.0.1:'+str(server.server_port),w,'cpu')
        a=s.stats(jobs[0],'test',0,raw)
        assert a['requests']==3 and a['output_tokens']==12 and a['merged_requests']==1 and a['itl_intervals']==6 and a['failed']==0
        raw[0]['ids'].pop()
        try:s.stats(jobs[0],'test',0,raw)
        except AssertionError:pass
        else:raise RuntimeError('bad output length accepted')
        print(k,'SSE + bad length + merged exclusion OK')
finally:server.shutdown()
del s.WAVES['test']
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    for i in range(len(jobs)):
        c=jobs[i]
        x="num_gpu_blocks_override=3072 GPU KV cache size: 13,919 tokens\n" if c["capacity"]==3072 else "num_gpu_blocks_override=1536 GPU KV cache size: 6,959 tokens\n"
        if c['arm']!='A':
            x+='RLT CUDA Graph startup warmup complete: '+str(185 if c['auto'] else 160)+' per-op graphs\n'
            if c["auto"]:x+='RLT shared TP graphs: FULL='+str(tuple(s.DEC))+' PIECEWISE='+str(tuple(s.PIECE))+'\n'
            if c['auto']:x+='RLT shared TP uniform-prefill graphs='+str(tuple((m,n//m) for n,m in s.FULL))+'\n'
        x+=' '.join(s.rt.command(c,0))
        (d/'engine.log').write_text(x)
        s.startup.save_startup(c,d,{'started':0,'ready':5})
        s.resources(c,d)
        try:s.resources({**c,'capacity':1536 if c["capacity"]==3072 else 3072},d)
        except AssertionError:pass
        else:raise RuntimeError('wrong KV allowed')
print('resource checks + incorrect KV rejection OK')
print(plan['input_sha'],plan['formal'],'formal windows, 21 services')
