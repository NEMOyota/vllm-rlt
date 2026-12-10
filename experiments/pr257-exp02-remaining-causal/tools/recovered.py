import torch, re, json
from pathlib import Path


def snapshot(model, md, rank, rows, j, path, stem="victim-recovered"):
    groups = {
        n: g
        for g in json.load(open(path / "ranks.json"))[rank]["groups"]
        for n in g["names"]
    }
    values = {}
    pages = {}
    pos = rows[j][1]
    for l in model.layers:
        for pn, o in enumerate(l.conv_states):
            name, kv = l.attn._pass_cache(pn)
            for k, t in ((name, kv), (o.prefix, o.kv_cache)):
                if k in values:
                    continue
                block = t.shape[2]
                win = re.search(r"sliding_window=(\d+)", groups[k]["params"])
                ix = torch.arange(max(0, pos - int(win[1]) + 1) if win else 0, pos)
                tb = md[k].block_table.cpu()
                pg = tb[j, ix // block].long()
                assert bool((pg > 0).all())
                values[k] = t[pg.to(t.device), :, (ix % block).to(t.device)].cpu()
                pages[k] = pg.unique().tolist()
    torch.save(
        dict(rows=rows, victim=j, pos=pos, values=values, pages=pages),
        path / f"{stem}-{rank}.pt",
    )
