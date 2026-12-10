"""Record the Triton launch choices in separate, untimed processes."""

import json
import sys

import torch
from replay import OUT, backend

name = sys.argv[1]
fn = backend(name)
mod = sys.modules[fn.__module__]
original = mod.bmm_kernel
rows = []


class Probe:
    def __getitem__(self, grid):
        def launch(*args, **kw):
            compiled = original[grid](*args, **kw)
            rows.append(
                dict(
                    grid=grid,
                    b=args[3],
                    m=args[4],
                    n=args[5],
                    k=args[6],
                    config=kw,
                    shared=compiled.metadata.shared,
                    registers=compiled.n_regs,
                )
            )
            return compiled

        return launch


mod.bmm_kernel = Probe()
for m in range(1, 129):
    a = torch.zeros((1, m, 4608), device="cuda", dtype=torch.bfloat16)
    b = torch.zeros((1, 64, 4608), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    fn(a, b)
(OUT / f"dispatch-{name}.json").write_text(json.dumps(rows))
