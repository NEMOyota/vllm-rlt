"""Portable trace export. Changes compression only. Preserve every decompressed JSON byte."""
import sys, gzip, hashlib, shutil, tempfile, tarfile, os, io, json, subprocess
from pathlib import Path
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main(root,arm):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        t=Path(tmp)
        src=root/'out'/f'diag-{arm}'/'profile'
        copies=[]
        for item in sorted(src.rglob('*.pt.trace.json.gz')):
            u=t/item.name.removesuffix('.gz')
            with gzip.open(item,'rb') as stream,u.open('wb') as f:shutil.copyfileobj(stream,f)
            copies.append(dict(source=str(item.relative_to(root)),gzip_sha256=sha(item),trace=u.name,raw_sha256=sha(u),size=u.stat().st_size))
        assert len(copies)==2
        (t/f'pair-{arm}.json').write_text(json.dumps(copies,indent=2))
        dest=root/f'ops-{arm}.tar.xz'
        env=dict(os.environ,XZ_OPT='-7 -T1')
        subprocess.run(['tar','cJf',dest,'-C',t,'.'],env=env,check=True)
        with tarfile.open(dest,'r:xz') as f:
            for rec in copies:
                with f.extractfile('./'+rec['trace']) as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==rec['raw_sha256']
        print(dest.name,dest.stat().st_size,sha(dest))
        (root/f'ops-{arm}.ok').write_text(sha(dest))
if __name__=='__main__':main(Path(__file__).resolve().parent.parent,sys.argv[1])
