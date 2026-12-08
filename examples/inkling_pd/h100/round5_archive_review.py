"""Recheck the published one-token archive without treating it as a 32-token run."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from native_batch_controls import plan, summarize


def review(path):
    with ZipFile(path) as archive, TemporaryDirectory() as temp:
        root = Path(temp)
        for name in ("steps.jsonl", "samples.jsonl", "off.json", "on.json"):
            (root / name).write_bytes(archive.read(name))
        stored = json.loads(archive.read("summary.json"))
        prompts = json.loads(archive.read("prompts.json"))
        if prompts != [[100 + (j * 17 + i * 113) % 10000 for j in range(128)] for i in range(8)]:
            raise ValueError("historical prompt definitions differ")
        for wave, _ in plan():
            checksum = stored["waves"][wave]["fp32_sha256"]
            data = archive.read(f"vectors/{checksum}.npy")
            vector = np.load(BytesIO(data), allow_pickle=False)
            if vector.shape != (200058,) or sha256(vector.tobytes()).hexdigest() != checksum:
                raise ValueError(f"corrupt logits for {wave}")
            (root / f"{wave}.npy").write_bytes(data)
        recalculated = summarize(root, prompts)
        if json.loads(json.dumps(recalculated)) != stored:
            raise ValueError("recomputed historical summary differs")
        a, b = [np.load(root / f"{wave}.npy").astype(np.float64) for wave in ("a0", "b0")]
        on = json.loads(archive.read("on.json"))
        controls = {}
        for row in (0, 1, 4):
            controls[row] = {}
            for _, width in (("a", 1), ("b", 4), ("c", 8)):
                tokens = [on[w][row]["token"] for w, n in plan() if n == width and row < width]
                controls[row][width] = dict(
                    waves=len(tokens), first_token_counts=dict(Counter(tokens))
                )
        return dict(
            archive_sha256=sha256(path.read_bytes()).hexdigest(),
            historical_summary_exact=True,
            identity=json.loads(archive.read("identity.json")),
            prompts_file_sha256=sha256(archive.read("prompts.json")).hexdigest(),
            probe_on_controls=controls,
            request0=dict(
                max_abs=float(np.max(np.abs(a - b))),
                rel_l2=float(np.linalg.norm(a - b) / np.linalg.norm(a)),
                cosine=float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))),
            ),
            available_output_indices=[0],
            full_logits_request_rows=[0],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(review(args.archive), indent=2) + "\n")
