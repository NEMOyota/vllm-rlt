from pathlib import Path
import torch, json, re


def install(rank, rows, model, md, xs):
    ref = torch.load(f"/frozen/entry-{rank}.pt", weights_only=False, map_location="cpu")
    org = ref["stage"]["rows"]
    L = len(org)

    def sig(s):
        return [s[0].split("qualC8s")[-1].split("-")[0], *s[1:]]

    assert list(map(sig, rows[:L])) == list(map(sig, org))
    assert torch.equal(xs[0][0, :L].cpu(), ref["inputs"][0][0, :L])
    assert torch.equal(xs[3][:L].cpu(), ref["inputs"][3][:L])
    groups = {
        n: g
        for g in json.load(open("/data/ranks.json"))[rank]["groups"]
        for n in g["names"]
    }
    seen = set()
    page = [set(), set()]
    writes = []
    count = 0
    for layer in model.layers:
        for pas, o in enumerate(layer.conv_states):
            n, kv = layer.attn._pass_cache(pas)
            for k, t in ((n, kv), (o.prefix, o.kv_cache)):
                if k in seen:
                    continue
                seen.add(k)
                st, dt, shape, stride, offset = ref["owners"][k]
                src = ref["caches"][st].view(t.dtype).as_strided(shape, stride, offset)
                assert (
                    list(t.shape[1:]) == shape[1:]
                    and list(t.stride()) == stride
                    and str(t.dtype) == dt
                )
                win = re.search(r"sliding_window=(\d+)", groups[k]["params"])
                block = t.shape[2]
                bt = md[k].block_table.cpu()
                for j, (_, pos, *_) in enumerate(rows):
                    ix = torch.arange(max(0, pos - int(win[1]) + 1) if win else 0, pos)
                    pg = bt[j, ix // block].long()
                    col = ix % block
                    assert bool((pg > 0).all()) and t.storage_offset() % stride[0] == 0
                    page[j >= L].update(
                        (
                            t.untyped_storage().data_ptr(),
                            t.storage_offset() // stride[0] + p,
                        )
                        for p in pg.tolist() + [int(md[k].slot_mapping[j]) // block]
                    )
                    if j < L:
                        source = src[
                            ref["meta"][k]["block_table"][j, ix // block].long(), :, col
                        ].contiguous()
                        a = pg.cuda()
                        b = col.cuda()
                        if not torch.equal(t[a, :, b].cpu(), source):
                            writes.append((t, a, b, source))
                            count += 1
    assert not page[0] & page[1]
    for t, a, b, src in writes:
        t[a, :, b] = src.cuda()
    return dict(
        replaced=count, targets=len(page[0]), controls=len(page[1]), owners=len(seen)
    )
