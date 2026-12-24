"""Host-side checks for the two gated experiments. No engine imports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [
        json.loads(s)
        for s in path.read_bytes().splitlines(keepends=True)
        if s.endswith(b"\n")
    ]


def one(rows, message):
    if len(rows) != 1:
        raise ValueError(f"{message} expected once, observed {len(rows)}")
    return rows[0]


def verify_case(events, request, mode, outstanding):
    """Use the timestamp BEFORE an actual poll, after the scheduler accepted abort."""

    def match(role, action, rid=None):
        return [
            e
            for e in events
            if e["role"] == role
            and e["action"] == action
            and (rid is None or e.get("rid") == rid)
        ]

    def unique(role, action, rid=None):
        return one(match(role, action, rid), f"{role}/{action}/{rid}")

    def require(test, desc):
        if not test:
            raise ValueError(desc)

    if mode not in ("scheduler", "http"):
        raise ValueError(mode)
    require(not any(outstanding.values()), f"worker not drained: {outstanding}")
    info = {}
    for kind in ("target", "sibling", "successor"):
        src = request[kind]["source"]
        linked = one([e for e in match("D", "received") if e["source"] == src], kind)
        rid = linked["rid"]
        p = unique("P", "publish", src)
        d = unique("D", "destination", rid)
        pr = unique("P", "receipt", src)
        dr = unique("D", "receipt", rid)
        pf = unique("P", "free", src)
        df = unique("D", "free", rid)
        require(
            p["t"] < pr["t"] <= pf["t"]
            and p["pages"] == pf["pages"]
            and bool(p["pages"]),
            f"P source lease missing or freed early {src}",
        )
        require(
            d["t"] < dr["t"] <= df["t"]
            and set(d["pages"]) <= set(df["pages"])
            and bool(d["pages"]),
            f"D destination changed or freed early {rid}",
        )
        require(not dr["failed"] and not pr["failed"], "native reported failure")
        handles = match("worker", "post", rid)
        require(bool(handles), f"no NIXL post for {rid}")
        completed = []
        for transfer in handles:
            polls = [
                e
                for e in match("worker", "poll", rid)
                if e["handle"] == transfer["handle"]
            ]
            require(
                all(e["state"] in ("PROC", "DONE") for e in polls), "bad NIXL state"
            )
            end = one([e for e in polls if e["state"] == "DONE"], "real DONE")
            release = one(
                [
                    e
                    for e in match("worker", "handle_free", rid)
                    if e["handle"] == transfer["handle"]
                ],
                "handle release",
            )
            require(
                transfer["start"] >= d["t0"]
                and transfer["start"] < end["t"] <= release["t"] <= dr["t"],
                f"invalid transfer ordering for {rid}",
            )
            completed.append((transfer, polls, end))
        first = match("D", "first", rid)
        if kind != "target":
            require(
                request[kind]["success"], f"{kind} did not generate its entire budget"
            )
            require(
                one(first, kind + " first")["t"] >= dr["t"]
                and not match("D", "accepted", rid),
                f"{kind} decoded early or was aborted",
            )
        info[kind] = dict(
            rid=rid, src=src, read=completed, df=df, pf=pf, dr=dr, d=d, first=first
        )
    x = info["target"]
    y = info["sibling"]
    z = info["successor"]
    require(len({v["rid"] for v in info.values()}) == 3, "reused request identity")
    require(
        x["d"]["batch"] == y["d"]["batch"]
        and set(x["d"]["pages"]).isdisjoint(y["d"]["pages"]),
        "sibling absent from the same transfer dispatch or shared target pages",
    )
    require(
        z["d"]["t"] > max(v["df"]["t"] for v in (x, y)),
        "successor posted before previous cleanup",
    )
    for role in ("P", "D", "worker"):
        require(
            len({e["pid"] for e in events if e["role"] == role}) == 1,
            f"{role} restarted",
        )
    for role in ("P", "D"):
        settled = match(role, "settled")
        require(
            settled
            and settled[-1]["free"] == settled[-1]["initial"]
            and settled[-1]["pending"] == 0
            and settled[-1]["requests"] == 0,
            "outstanding pages or request(s) on " + role,
        )
    accepted = match("D", "accepted", x["rid"])
    if not accepted:
        return dict(status="BLOCKED", reason="no accepted abort during the transfer")
    a = one(accepted, "accepted")
    require(a["reason"] == "FINISHED_ABORTED", "unexpected finish status")
    if mode == "http":
        close = match("client", "close")
        require(not match("D", "inject"), "scheduler injection contaminated HTTP test")
        if len(close) != 1 or close[0].get("rid") != x["rid"] or close[0]["t"] > a["t"]:
            return dict(
                status="BLOCKED", reason="HTTP close did not precede scheduler abort"
            )
    else:
        require(unique("D", "inject", x["rid"])["t"] <= a["t"], "abort not injected")
    for post, polls, end in x["read"]:
        pre = [
            e for e in polls if e["state"] == "PROC" and post["t"] <= e["t"] < a["t"]
        ]
        post_abort = [
            e
            for e in polls
            if e["state"] == "PROC" and a["t"] < e["start"] <= e["t"] < end["t"]
        ]
        if pre and post_abort:
            require(not request["target"].get("ids"), "cancelled READ delivered output")
            require(
                a["reserved"] and not x["first"], "target freed early or entered Decode"
            )
            require(
                x["df"]["t"] > end["t"] and set(x["d"]["pages"]) <= set(a["pages"]),
                "lost target pages while READ pending",
            )
            return dict(
                status="PASS",
                mode=mode,
                read=post["handle"],
                rid=x["rid"],
                first_proc_ns=pre[0]["t"],
                accept_ns=a["t"],
                late_proc_ns=post_abort[0]["t"],
                done_ns=end["t"],
                dest_free_ns=x["df"]["t"],
                source_free_ns=x["pf"]["t"],
                sibling=y["rid"],
                successor=z["rid"],
                reused=sorted(set(x["d"]["pages"]) & set(z["d"]["pages"])),
            )
    return dict(
        status="BLOCKED", reason="no same-handle post-accept PROC poll", mode=mode
    )


def check_transfer(producer, consumer):
    if producer.get("blocked") or consumer.get("blocked"):
        return {
            "status": "BLOCKED",
            "reasons": [producer.get("blocked"), consumer.get("blocked")],
        }
    a = one(producer["transfers"], "publish")
    b = one(consumer["transfers"], "import")
    if (
        not a["fields"]
        or a["length"] != b["length"]
        or set(a["fields"]) != set(b["fields"])
    ):
        return {
            "status": "BLOCKED",
            "reason": "owner identities or lengths do not match",
        }
    mismatches = {
        field: sorted(k for k in a["fields"] if a[field][k] != b[field].get(k))
        for field in ("active", "fields", "sent_pages")
    }
    guards = bool(b["guard_before"]) and b["guard_before"] == b["guard_after"]
    return dict(
        status="PASS" if guards and not any(mismatches.values()) else "FAIL",
        owners=len(a["fields"]),
        mismatches=mismatches,
        canary=guards,
        exhaustive=b["exhaustive"],
    )


def compare_vectors(root, left, right):
    import numpy as np

    def vector(x):
        p = (Path(root) / x["file"]).resolve()
        if not p.is_relative_to(Path(root).resolve()):
            raise ValueError("logit file outside this run")
        if hashlib.sha256(p.read_bytes()).hexdigest() != x["sha256"]:
            raise ValueError("saved logits digest mismatch")
        v = np.load(p, allow_pickle=False)
        if (
            v.ndim != 1
            or v.dtype != np.float32
            or not np.isfinite(v).all()
            or v.size < 2
        ):
            raise ValueError("expected finite full FP32 logits")
        return v

    a, b = vector(left), vector(right)
    if a.shape != b.shape:
        raise ValueError("unequal vocabularies")

    def top(v):
        j = np.argsort(-v, kind="stable")[:2]
        return dict(
            ids=j.tolist(), values=v[j].tolist(), margin=float(v[j[0]] - v[j[1]])
        )

    d = np.abs(a.astype(np.float64) - b)
    return dict(
        same_bytes=a.tobytes() == b.tobytes(),
        different_values=int((a != b).sum()),
        max_abs=float(d.max()),
        argmax_abs=int(d.argmax()),
        mean_abs=float(d.mean()),
        left=top(a),
        right=top(b),
    )


def geometry(steps):
    """Compare real input layout and write positions on each physical invocation.

    Collapse repeated Pass calls solely for cross-runner comparison. The complete
    list and dispatch route are also retained on disk. Never infer a missing row.
    """
    result = []
    for s in steps:
        required = (
            "requests",
            "padded_requests",
            "live",
            "physical",
            "rows",
            "positions",
            "tokens",
            "logits_indices",
            "query_start",
            "lengths",
            "slots",
            "tables",
            "slot_shape",
            "table_shapes",
        )
        if (
            any(s.get(k) is None for k in required)
            or not s["rows"]
            or not s["slots"]
            or not s["tables"]
        ):
            raise ValueError("incomplete physical layout")
        key = {k: s[k] for k in required}
        if s["requests"] != 1 or s["live"] <= 0 or s["physical"] < s["live"]:
            raise ValueError("not an isolated replay")
        if result and result[-1] == key:
            continue
        result.append(key)
    if not result:
        raise ValueError("missing batch geometry")
    return result


def compare_case(root, sample):
    ref, arm = sample["identity"]["baseline"], sample["identity"]["arm"]
    key = sample["key"]
    target = len(sample["history"])
    diag = {}
    issues = []
    layout = {}
    scores = {}
    delivered = {}
    for side in (ref, arm):
        scores[side] = {}
        layout[side] = {}
        for leg in ("local", "split"):
            path = Path(root) / side / key / leg
            run = read(path / "results.json")
            delivered[side, leg] = run["ids"][-1]
            if run["ids"][:-1] != sample["history"] or len(run["ids"]) != target + 1:
                raise ValueError(f"{side} {leg} history drift")
            if (
                side == arm
                and leg == "split"
                and (
                    not run.get("transfer")
                    or run["transfer"].get("status") != "PASS"
                    or run["transfer"].get("owners") != 96
                )
            ):
                issues.append([side, leg, "INCOMPLETE_TRANSFER_AUDIT"])
            if run.get("transfer", {}).get("status") in ("BLOCKED", "FAIL"):
                issues.append([side, leg, run["transfer"]["status"]])
            parts = run["roles"]
            if list(parts) != (["P"] if leg == "local" else ["P", "D"]):
                raise ValueError("missing or out-of-order roles")
            scores[side][leg] = [v for r in parts for v in parts[r]["vectors"]]
            if [x["position"] for x in scores[side][leg]] != list(range(target + 1)):
                raise ValueError("missing or duplicate sample")
            layout[side][leg] = {r: geometry(parts[r]["geometry"]) for r in parts}
            # Both implementations could drift to the same wrong prefix. Also
            # verify what actually entered the model, independently of HTTP.
            expected = sample["prompt"] + sample["history"]
            for role, steps in layout[side][leg].items():
                low, high = 0, len(expected)
                if leg == "split":
                    if role == "P":
                        high = len(sample["prompt"])
                    else:
                        low = len(sample["prompt"])
                seen = set()
                for step in steps:
                    seen.update(step["positions"])
                    if (
                        len(step["tokens"]) != step["live"]
                        or len(step["positions"]) != step["live"]
                        or any(
                            not low <= i < high or expected[i] != v
                            for i, v in zip(
                                step["positions"], step["tokens"], strict=True
                            )
                        )
                    ):
                        issues.append(
                            [side, leg, role, "INPUT_TOKEN_OR_POSITION_MISMATCH"]
                        )
                        break
                if seen != set(range(low, high)):
                    issues.append([side, leg, role, "INCOMPLETE_INPUT_COVERAGE"])
            if run["ids"][-1] != sample["next_token"][side] and leg == "split":
                issues.append([side, "UNREPRODUCED_FREE_TOKEN"])
    for leg in ("local", "split"):
        base_layout = layout[ref][leg]
        arm_layout = layout[arm][leg]
        delta = {}
        for role in base_layout:
            if len(base_layout[role]) != len(arm_layout[role]):
                delta[role] = [len(base_layout[role]), len(arm_layout[role])]
            else:
                delta[role] = [
                    dict(call=i, fields=[k for k in x if x[k] != y[k]])
                    for i, (x, y) in enumerate(
                        zip(base_layout[role], arm_layout[role], strict=True)
                    )
                    if x != y
                ]
        matched = not any(delta.values())
        if not matched:
            issues.append([leg, "UNMATCHED_GEOMETRY"])
        diag[leg] = dict(matched=matched, layout_difference=delta)
    for side in (ref, arm):
        # A local request uses one engine for both legs. Require matching
        # physical shape and position on every step. Save allocator deltas
        # separately across different cache pools, never assume identical page IDs.
        local = layout[side]["local"]["P"]
        paired = layout[side]["split"]["P"] + layout[side]["split"]["D"]
        ident = (
            "requests",
            "padded_requests",
            "live",
            "physical",
            "positions",
            "tokens",
            "logits_indices",
            "query_start",
            "lengths",
            "slot_shape",
            "table_shapes",
        )
        same = len(local) == len(paired) and all(
            all(x[k] == y[k] for k in ident) for x, y in zip(local, paired)
        )
        diag[side + "_local_vs_split"] = dict(
            same_shape_position_history=same,
            physical_table_and_slot_equal=local == paired,
        )
        if not same:
            issues.append([side, "CONTROL_GEOMETRY_MISMATCH"])
    for name, bl, cl in (
        ("split", (ref, "split"), (arm, "split")),
        ("local", (ref, "local"), (arm, "local")),
        ("reference_handoff", (ref, "local"), (ref, "split")),
        ("plugin_handoff", (arm, "local"), (arm, "split")),
    ):
        left = scores[bl[0]][bl[1]]
        right = scores[cl[0]][cl[1]]
        rows = [compare_vectors(root, x, y) for x, y in zip(left, right, strict=True)]
        if name in ("local", "split"):
            for key_pair, field in ((bl, "left"), (cl, "right")):
                if rows[-1][field]["ids"][0] != delivered[key_pair]:
                    issues.append([*key_pair, "SAMPLED_TOKEN_AND_LOGITS_DIFFER"])
        diag.setdefault(name, {}).update(
            first_logits_difference=next(
                (j for j, v in enumerate(rows) if not v["same_bytes"]), None
            ),
            first_token_difference=next(
                (
                    j
                    for j, v in enumerate(rows)
                    if v["left"]["ids"][0] != v["right"]["ids"][0]
                ),
                None,
            ),
            at_target=rows[-1],
            vectors=rows,
        )
    tip = diag["split"]["at_target"]
    reproduced = (tip["left"]["ids"][0], tip["right"]["ids"][0]) == (
        sample["next_token"][ref],
        sample["next_token"][arm],
    )
    if diag["split"]["first_token_difference"] != target:
        issues.append(["FIRST_TOKEN_CONFLICT_MOVED"])
    if not reproduced:
        issues.append(["HISTORICAL_PAIR_NOT_REPRODUCED"])
    return dict(
        key=key,
        comparison=f"{arm}/{ref}",
        target=target,
        reproduced=reproduced,
        status="FAIL"
        if any("FAIL" in x for x in issues)
        else "BLOCKED"
        if issues
        else "MATCHED",
        issues=issues,
        detail=diag,
    )
