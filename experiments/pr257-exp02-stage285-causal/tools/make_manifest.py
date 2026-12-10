"""Index compact files; historical and live raw tensors remain on the experiment host."""
from pathlib import Path
import hashlib,json,sys
root=Path(sys.argv[1])
paths=sorted(p for p in root.rglob('*') if p.is_file() and p.name not in ('MANIFEST.json','SHA256SUMS') and '__pycache__' not in p.parts)
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
m=[dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=sha(p)) for p in paths]
(root/'MANIFEST.json').write_text(json.dumps(dict(raw_root='nemo-server:/home/nemo/experiments/stage285.uMSWOU',files=m),indent=2)+'\n')
paths.append(root/'MANIFEST.json')
(root/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(root)}\n' for p in paths))
