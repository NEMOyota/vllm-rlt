"""Record the attention planner results returned to the pinned model runner."""

from hashlib import sha256

import numpy as np
import torch

# Block and write tables are saved separately with an allocator-aware mapping.
FIELDS = (
    "num_actual_tokens",
    "num_decodes",
    "num_decode_tokens",
    "num_prefills",
    "num_prefill_tokens",
    "max_query_len",
    "max_seq_len",
    "max_num_splits",
    "query_start_loc",
    "seq_lens",
    "query_lens_cpu",
    "seq_lens_cpu",
    "causal",
    "use_cascade",
    "common_prefix_len",
    "scheduler_metadata",
    "num_splits",
    "has_initial_state",
    "query_start_loc_p",
    "query_start_loc_d",
    "is_prefill",
)


def describe(value):
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().contiguous().numpy()
    elif isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
    elif value is None or isinstance(value, (int, bool, float)):
        return value
    else:
        raise ValueError(f"unsupported planner field type: {type(value)}")
    return dict(
        shape=list(array.shape),
        dtype=str(array.dtype),
        values=array.tolist() if array.size <= 512 else sha256(array.tobytes()).hexdigest(),
    )


def planner_metadata(mapping):
    groups, names = [], {}
    seen = {}
    for name in sorted(mapping):
        meta = mapping[name]
        identity = id(meta)
        if identity not in seen:
            seen[identity] = len(groups)
            groups.append(
                dict(
                    type=f"{type(meta).__module__}.{type(meta).__qualname__}",
                    fields={k: describe(getattr(meta, k)) for k in FIELDS if hasattr(meta, k)},
                )
            )
        names[name] = seen[identity]
    if not names:
        raise ValueError("empty attention metadata at a real worker step")
    return dict(owners=names, plans=groups)
