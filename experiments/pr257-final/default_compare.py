import argparse
import json
import re
from pathlib import Path


def check(upstream, candidate):
    def read(path):
        return json.loads(path.read_text())

    ur, ar = (read(p / "ranks.json") for p in (upstream, candidate))
    result = []
    for rank in range(len(ur)):
        if (
            len(ur) != len(ar)
            or ur[rank]["rank"] != rank
            or ar[rank]["rank"] != rank
            or ur[rank]["enabled"]
            or ar[rank]["enabled"]
        ):
            raise ValueError("unexpected default gate or rank mapping")
        for n in (3, 5, 6, 7):

            def path(p):
                return [
                    [
                        r["op"],
                        r["depth"],
                        r["live"],
                        r["physical"],
                        r["path"],
                        r["pos"],
                        [re.sub(r"-[a-z0-9]{8}$", "", k) for k in r["req"]],
                    ]
                    for r in read(p / f"width{n}-r{rank}.json")
                ]

            left, right = path(upstream), path(candidate)
            result.append(
                dict(
                    rank=rank,
                    live=n,
                    steps=[len(left), len(right)],
                    matching=bool(left) and left == right,
                )
            )
    gen = [
        [json.loads(line) for line in (p / "width_outputs.jsonl").read_text().splitlines()]
        for p in (upstream, candidate)
    ]
    return dict(outputs=bool(gen[0]) and gen[0] == gen[1], ranks=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("upstream", type=Path)
    p.add_argument("candidate", type=Path)
    a = p.parse_args()
    print(json.dumps(check(a.upstream, a.candidate), indent=2))
