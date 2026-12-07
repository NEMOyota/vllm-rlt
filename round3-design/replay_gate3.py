"""Replay proposed comparison against original BF16 exports without changing qualification."""
import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import torch
from state_contract import compare_state

def bf16_tensors(raw):
    # Safetensors header offsets are relative to the end of its JSON header.
    # Decode only the BF16 format present here. Preserve signed zeros and NaN bits.
    start = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:start])
    result = {}
    cursor = 0
    for name, spec in sorted(((k, v) for k, v in header.items() if k != "__metadata__"),
                             key=lambda kv: kv[1]["data_offsets"][0]):
        begin, end = spec["data_offsets"]
        shape = tuple(spec["shape"])
        assert spec["dtype"] == "BF16" and begin == cursor
        assert end - begin == math.prod(shape) * 2 and start + end <= len(raw)
        result[name] = np.ndarray(shape, dtype="<u2", buffer=raw, offset=start + begin)
        cursor = end
    assert start + cursor == len(raw)
    return result


HERE = Path(__file__).resolve().parent
ARCHIVE_SHA = "9328d3d8222770fae1499fc128e4003af6f3a90fe7b64865b065e1d06165c873"
CONFIG_SHA = "89650f69a824ff354a3d70476c6eb6e09162ed0f5515d9f6e5f5953a44e87ed7"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=HERE / "validation/model-config.json")
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    if hashlib.sha256(config_bytes).hexdigest() != CONFIG_SHA:
        raise ValueError("unexpected model configuration SHA-256")
    prefix = "gate3-chunk/chunk/"
    names = [f"failed-{r}/pages.0.safetensors" for r in ("ref", "src", "dst")]
    required = {prefix + name for name in [*names, "prefill-regions.json"]}
    blobs = {}
    with args.archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("unexpected evidence archive SHA-256")
        source.seek(0)
        with tarfile.open(fileobj=source, mode="r|gz") as archive:
            for member in archive:
                if member.isfile() and member.name in required:
                    blobs[member.name.removeprefix(prefix)] = archive.extractfile(member).read()
    groups = json.loads(blobs.pop("prefill-regions.json"))["results"][0]["group_layers"]
    roles = [bf16_tensors(blobs.pop(name)) for name in names]
    keys = {name for group in groups for name in group}
    assert len(keys) == 96 and all(s.keys() == keys for s in roles)
    cfg = json.loads(config_bytes)["text_config"]
    totals = dict(ref_p_effective=0, ref_p_padding=0, p_d_full=0)
    for name in sorted(keys):
        tensors = [torch.from_numpy(s[name].copy()).view(torch.bfloat16) for s in roles]
        ranges = None
        if ".conv_state" in name:
            local = int(name.split(".")[2]) in cfg["local_layer_ids"]
            dim = cfg["swa_head_dim" if local else "head_dim"]
            heads = cfg["swa_num_key_value_heads" if local else "num_key_value_heads"]
            assert heads == tensors[0].shape[1]
            hidden = cfg["hidden_size"] // heads
            ranges = [(0, dim), (dim, dim), (2*dim, hidden), (2*dim+hidden, hidden)]
        result = compare_state(*tensors, ranges)
        for k,v in result.items():
            totals[k] += v
    assert totals == dict(ref_p_effective=0, ref_p_padding=24576, p_d_full=0)
    print(json.dumps(dict(scope="CPU historical snapshot replay", states=len(keys), **totals)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
