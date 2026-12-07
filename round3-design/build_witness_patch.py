"""Build a review-only qualification patch against the locally archived baseline."""
import difflib
from pathlib import Path


HERE = Path(__file__).resolve().parent
PREFIX = "examples/inkling_pd/h100/"
BASE = HERE.parent / PREFIX


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"baseline anchor changed: {old[:64]}")
    return source.replace(old, new)


check = (BASE / "check.py").read_text(encoding="utf8")
check = change(check, "import shutil", "import os\nimport shutil")
check = change(check, "from safetensors import safe_open", """from safetensors import safe_open
from state_contract import compare_state""")
check = change(check, "    rows = []\n", """    rows = []
    semantic = os.environ.get("RLT_QUAL_CONV_SEMANTIC") == "1"
""")
start = check.index("            for name in keys:")
end = check.index("        for pos in range", start)
check = check[:start] + '''            owners = [json.loads((root / role / f"owners-{rank}.json").read_text())
                      for role in ("ref", "src", "dst")]
            if any(keys != set(c) or c != owners[0] for c in owners):
                raise ValueError("owner contracts differ or do not cover all snapshots")
            for name in sorted(keys):
                tensors = [role.get_tensor(name) for role in (ref, src, dst)]
                meta = owners[0][name]
                conv = ".conv_state" in name
                if (tensors[0].ndim != 3 or list(tensors[0].shape[1:]) != meta["head_shape"]
                        or conv != (meta["ranges"] is not None)):
                    raise ValueError(f"missing owner or invalid head shape for {name}")
                counts = compare_state(*tensors, meta["ranges"])
                exact = (counts["ref_p_effective"] == 0 and counts["p_d_full"] == 0
                         and (semantic or counts["ref_p_padding"] == 0))
                rows.append(dict(kind="state", rank=rank, name=name, group=meta["group"],
                                 ranges=meta["ranges"], exact=exact, **counts))
''' + check[end:]
check = change(check, "exact=bool(np.array_equal(ref, actual)),",
               """kind="logits",
                    exact=(ref.shape == actual.shape and ref.dtype == actual.dtype
                           and ref.tobytes() == actual.tobytes()),""")
check = change(check, '        logits = pairwise(root, length, tp)', '''        try:
            observations = pairwise(root, length, tp)
        except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
            observations = [dict(kind="comparison_error", exact=False, error=str(exc))]
        # Save observations before the independently generated request.
        (output / f"comparison-{length}.json").write_text(json.dumps(observations))
        logits = [r for r in observations if r["kind"] == "logits"]''')
check = change(check, 'if ref != natural or not all(r["exact"] for r in logits):',
               'if ref != natural or len(logits) != 5 * tp or not all(r["exact"] for r in observations):')
witness = (BASE / "witness.py").read_text(encoding="utf8")
witness = change(witness, "        group = runner._execute_loop_group", '''        contexts = runner.vllm_config.compilation_config.static_forward_context
        owners = {}
        for group_id, cache_group in enumerate(runner.kv_cache_config.transfer_groups):
            for name in cache_group.layer_names:
                view = runner.kv_caches_by_layer[name]
                ranges = None
                if ".conv_state" in name:
                    conv = contexts[name]
                    if (conv.prefix != name or conv.head_size != view.shape[-1]
                            or conv.num_kv_heads != view.shape[1]):
                        raise ValueError(f"conv owner/view mismatch: {name}")
                    ranges = conv.stream_ranges
                owners[name] = dict(group=group_id, head_shape=[view.shape[1], view.shape[3]],
                                    ranges=ranges)
        (root / label / f"owners-{rank}.json").write_text(json.dumps(owners))
        group = runner._execute_loop_group''')
witness = change(witness, 'label == "dst" and length == 32 and',
                 'label == "dst" and')
witness = change(witness, "        def capture(step, output, args, kwargs):",
                 '''        def capture(step, output, args, kwargs):
            spans = [dict(request=s.request_id, depth=s.depth, prefill=s.prefill,
                          start=s.token_start, end=s.token_end) for s in step.spans]
            with (root / label / f"spans-{rank}.jsonl").open("a") as f:
                print(json.dumps(dict(op=step.op.name, spans=spans)), file=f)''')
witness = change(witness, '                    exchange(runner, CacheHandoff(label, "pages", length, req.block_ids, True))',
                 '''                    (root / label / f"blocks-{rank}.json").write_text(
                        json.dumps(dict(request=req.req_id, blocks=req.block_ids)))
                    exchange(runner, CacheHandoff(label, "pages", length, req.block_ids, True))''')
witness = change(witness, '                        exchange(runner, CacheHandoff(label, "pages", length, blocks, True))',
                 '''                        (root / label / f"blocks-{rank}.json").write_text(
                            json.dumps(dict(request=span.request_id, blocks=blocks)))
                        exchange(runner, CacheHandoff(label, "pages", length, blocks, True))''')


def diff(name, old, new):
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                   fromfile="a/"+PREFIX+name if old else "/dev/null", tofile="b/"+PREFIX+name))


if __name__ == "__main__":
    patch = "".join(diff(name, (BASE / name).read_text(encoding="utf8"), source)
                    for name, source in [("check.py", check), ("witness.py", witness)])
    patch += diff("state_contract.py", "", (HERE / "state_contract.py").read_text(encoding="utf8"))
    with (HERE / "qualification-review.patch").open("w", encoding="utf8", newline="\n") as out:
        out.write(patch)
