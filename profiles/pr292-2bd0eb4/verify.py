"""Check the published HTTP traces, logit hashes and diagnostics. Python 3.12 and NumPy."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,sys,tarfile,tempfile,subprocess,shutil
def check_sums(d):
 files=0
 for row in (d/'SHA256SUMS.txt').read_text().splitlines():
  e,n=row.split('  ',1)
  with (d/n).open('rb') as f:
   if hashlib.file_digest(f,'sha256').hexdigest()!=e:raise ValueError(n)
  files+=1
 print(files,'files checked in',d,flush=True)
def main():
 if not __debug__:raise RuntimeError('Rerun with Python assertions enabled')
 p=argparse.ArgumentParser()
 p.add_argument('--timeline',type=Path,help='Rebuild PNG from the four JSON traces using Pillow')
 a=p.parse_args()
 root=Path(__file__).resolve().parent
 check_sums(root)
 with tempfile.TemporaryDirectory() as td:
  d=Path(td)
  for n in ('review.tgz','service-logs.tar.xz'):
   with tarfile.open(root/'raw'/n) as t:t.extractall(d,filter='data')
  check_sums(d)
  for sub in ['out','kit']:
   for f in (root/sub).rglob('*'):
    if f.is_file() and '__pycache__' not in f.parts:
     assert (d/f.relative_to(root)).read_bytes()==f.read_bytes(),f
  run=lambda *args:subprocess.run([sys.executable,'-B',*args],cwd=d,check=True)
  run('out/offline/checkdata.py','out')
  sources={x['source_file']:x['sha256'] for x in csv.DictReader((root/'raw/source-hashes.csv').open())}
  targets=json.loads((d/'out/logit-comparison.json').read_text())
  assert len(targets)==56 and not any(t.get('missing') for t in targets)
  for t in targets:
   base='{method}3r{i:03}-{rank}'.format(**t)
   h=[sources[f'out/diag-{s}/logits/p292{base}.npy'] for s in 'AB']
   assert (h[0]==h[1])==t['exact']
  print('All 56 logit-pair equality flags agree with original serialized vector hashes.',flush=True)
  for arm in 'AB':
   raw=root/'raw'/f'ops-{arm}.tar.xz'
   with tarfile.open(raw) as z:
    z.extractall(d/'traces',filter='data')
   rows=json.loads((d/'traces'/f'pair-{arm}.json').read_text())
   assert len(rows)==2
   for rec in rows:
    f=d/'traces'/rec['trace']
    assert f.stat().st_size==rec['size']
    with f.open('rb') as src:
     assert hashlib.file_digest(src,'sha256').hexdigest()==rec['raw_sha256']
    assert rec['gzip_sha256']==sources[rec['source']]
    if a.timeline:
     p=d/rec['source']
     p.parent.mkdir(exist_ok=True)
     with f.open('rb') as src,gzip.open(p,'wb',compresslevel=1) as dst:shutil.copyfileobj(src,dst)
  print('Four raw trace streams verified.',flush=True)
  if a.timeline:
   for n in ['trace-A.json','trace-B.json','profile.csv','timeline.png']:(d/'out'/n).unlink()
   run('kit/trace292.py','out')
   got=list(csv.DictReader((d/'out/profile.csv').open()))
   expected=list(csv.DictReader((root/'out/profile.csv').open()))
   assert got==expected
   if a.timeline.resolve().is_relative_to(root):raise ValueError('Choose a new destination outside the evidence directory')
   with a.timeline.open('xb') as f:f.write((d/'out/timeline.png').read_bytes())
   print('Profile rows reproduced:',len(got),flush=True)
if __name__=='__main__':main()
