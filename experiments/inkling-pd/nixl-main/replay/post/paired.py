"""Per-round scores for every predeclared native, equal-budget and sensitivity comparison."""

import argparse
from collections import Counter
from pathlib import Path
from reduce import RATIOS, EXTRAS, PRIMARY, ratio, table
from insights import records, num


def paired(root, show=False):
    w = {
        (r["arm"], r["case"], int(r["round"])): r for r in records(root / "windows.csv")
    }
    out = []
    for a, b in PRIMARY:
        counts = Counter()
        for (arm, case, n), x in w.items():
            if arm != a or (b, case, n) not in w:
                continue
            y = w[b, case, n]
            assert x["plan_sha256"] == y["plan_sha256"]
            v = dict(
                reference=a,
                arm=b,
                case=case,
                round=n,
                left_launch=x["session"],
                right_launch=y["session"],
                failures=int(x["failed"]) + int(y["failed"]),
            )
            for key in RATIOS + EXTRAS:
                r = num(x, key)
                s = num(y, key)
                v["ref_" + key] = r
                v["arm_" + key] = s
                v[key + "_score"] = ratio(r, s, key)
            valid = not v["failures"] and all(
                v[k + "_score"] is not None for k in RATIOS
            )
            v["above95"] = sum(v[k + "_score"] >= 95 for k in RATIOS) if valid else None
            v["complete"] = valid
            out.append(v)
            if not case.startswith("W"):
                continue
            if valid:
                counts[n] += v["above95"]
            if show and case in (
                "W1-c1-n64",
                "W4-c32-n64",
                "W6-c8-n256",
                "W7-c32-n256",
            ):
                print(
                    "%s/%s %d %-12s %7.2f→%7.2f %s"
                    % (
                        b,
                        a,
                        n,
                        case,
                        float(x["tps"]),
                        float(y["tps"]),
                        " ".join("%.1f" % v[q + "_score"] for q in RATIOS)
                        if valid
                        else "INCOMPLETE",
                    )
                )
        if counts:
            print(b + "/" + a, dict(counts))
    table(root / "individual-rounds.csv", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--show", action="store_true")
    a = p.parse_args()
    paired(a.root, a.show)
