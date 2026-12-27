"""List environmental warnings separately from injected exceptions and timed JIT events."""
import csv, re, sys
from pathlib import Path

def collect(root,dest):
    strings={
        "optional_mooncake_ep":"Module mooncake.ep was found but failed to import",
        "libibverbs_missing":"ImportError: libibverbs.so.1:",
        "fabric_denied":"CUDA_ERROR_NOT_PERMITTED",
        "posix_fallback":"FABRIC handles failed on this host",
        "tp_backend_order":"Using ['FLASHINFER', 'CUSTOM', 'SYMM_MEM', 'PYNCCL'] all-reduce",
        "missing_flashinfer_prebuilt":"FlashInfer's precompiled kernels are missing",
        "shm_cleanup":"leaked shared_memory",
        "semaphore_cleanup":"leaked semaphore",
        "injection":"Fused loop step failed on rank 1",
        "implicit_loop_executor":"Using LoopMultiprocExecutor for async TP (native output rank)",
    }
    rows=[]
    extracts=[]
    for p in sorted(root.glob("*/engine.log")):
        text=p.read_text(errors="replace").splitlines()
        row={"job":p.parent.name}
        for code,signature in strings.items():
            idx=[i for i,l in enumerate(text,1) if signature in l]
            row[code]=len(idx)
            if idx:
                extracts.append(dict(job=row["job"],line=idx[0],category=code,example=text[idx[0]-1][:420]))
        rows.append(row)
    assert rows
    for f,rs in [("environment-counts.csv",rows),("environment-examples.csv",extracts)]:
        with (dest/f).open('w',newline='') as stream:
            w=csv.DictWriter(stream,list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    print(len(rows), {key:sum(bool(r[key]) for r in rows)for key in strings})

if __name__=="__main__":collect(*map(Path,sys.argv[1:]))

