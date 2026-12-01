"""Phase 2.3.2: two B3 HITs, one D0/D1 pair each; keep exact-output correctness DIAGNOSTIC."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.ascend_phase2.hit_controls import PROBES, check_row, compare_case, run_lane
from benchmarks.ascend_phase2.report import compare_outputs
from benchmarks.ascend_phase2.w4_off import FINAL, IDENTITY, ROOT, read
from benchmarks.ascend_prefix_resident_capacity import fingerprint
from benchmarks.incremental_prefix_hash import git, save

CASES = PROBES[1:]
LABELS = ("D0", "D1")


def prepare(source, p):
    refs = read(source / "references.json")[p.case]
    historical = compare_case(source, p, refs)
    if (
        historical.get("finding") != "hit_divergence_only_with_paged_fia_enabled"
        or historical["issues"]
    ):
        raise ValueError(f"{p.case}: historical FIA-only HIT controls missing")
    old = read(source / f"{p.case}-D0.json")
    first = dict(request=p.request, field="ids", position=p.position, a=p.cold, b=p.hit)
    if compare_outputs(old["data"]["outputs"], refs["D1"]["data"]["outputs"]) != first:
        raise ValueError(f"{p.case}: historical D0/D1 signature changed")
    identity = old["identity"]
    if (
        "910B3" not in identity["chip"].upper()
        or identity["card"] != p.card
        or identity["sha"] != FINAL
        or identity["local"] != 0
        or identity["hf32"] is not False
    ):
        raise ValueError(f"{p.case}: historical B3 identity mismatch")
    jobs = [
        dict(old["job"], name=f"{p.case}-{label}", kind="fia-hit", paged=label == "D1")
        for label in LABELS
    ]
    return dict(D0=old["data"], D1=refs["D1"]["data"], identity=identity, jobs=jobs)


def compare(p, rows, refs):
    issues = []
    facts = {}
    for label in LABELS:
        data = rows[label]
        old = refs[label]
        for k in ("input_sha", "fixture_sha", "outputs", "hits", "rows", "fia"):
            if data[k] != old[k]:
                issues.append(f"{label}: historical {k} changed")
        if (
            not check_row(data, p, label)
            or data["primer_hits"] != [0]
            or data["primer_input_sha"] != refs["D0"]["primer_input_sha"]
        ):
            issues.append(f"{label}: fixture, completion or donor mismatch")
        proof = data["proof"]
        ids = data["outputs"][0]["ids"]
        head = proof["logits"]
        if (
            proof["donor"] != proof["borrowed"]
            or proof["donor"] != proof["at_release"]
            or proof["donor"]["hit"] != data["hits"][0]
            or proof["donor"]["layers"] != 24
            or len(proof["donor"]["depths"]) != 4
        ):
            issues.append(f"{label}: donor/borrowed prefix KV mismatch or missing coverage")
        if (
            set(proof["geometry"]) != {"0", "1", "2", "3"}
            or proof["target_fia_calls"] != data["fia"]
            or data["fia"] != (96 if label == "D1" else 0)
            or (proof["sample"]["layer"], proof["sample"]["depth"]) != (0, 0)
        ):
            issues.append(f"{label}: unexpected coverage or attention path")
        if (
            head["position"] != p.position
            or head["history"] != ids[: p.position - 1]
            or head["argmax"] != ids[p.position - 1]
        ):
            issues.append(f"{label}: misaligned CODA history or greedy token")
        facts[label] = dict(
            hits=data["hits"],
            rows=data["rows"],
            fia=data["fia"],
            logits=head,
            donor_equals_borrowed=proof["donor"] == proof["borrowed"],
            preserved_through_release=proof["borrowed"] == proof["at_release"],
        )
    c, d = rows["D0"], rows["D1"]
    donor_agrees = all(
        [r[k] for r in c["proof"]["donor"]["depths"]]
        == [r[k] for r in d["proof"]["donor"]["depths"]]
        for k in ("k", "v")
    )
    if not donor_agrees:
        issues.append("D0/D1 donor prefix contents differ before target admission")
    first = compare_outputs(c["outputs"], d["outputs"])
    if (
        first != dict(request=0, field="ids", position=p.position, a=p.cold, b=p.hit)
        or facts["D0"]["logits"]["history"] != facts["D1"]["logits"]["history"]
    ):
        issues.append("D0/D1 first divergence or common history changed")
    replay = d["replay"]
    samples = [r["proof"]["sample"] for r in (c, d)]
    same = all(s["qkv_sha"] == replay["qkv_sha"] for s in samples)
    if not same or not all(s["sdpa_sha"] == replay["recorded_sdpa_sha"] for s in samples):
        issues.append("D0 and D1 sampled Q/K/V or same-input SDPA output differs")
    if not all(replay["reproduced"].get(k) for k in ("fia", "sdpa")):
        issues.append("frozen replay did not reproduce both observed attention outputs")
    bad = {k: replay[k]["bad"] for k in ("fia_fp64", "sdpa_fp64", "fia_sdpa")}
    if issues:
        finding = "evidence_needs_review"
    elif any(bad.values()):
        finding = "attention_error_exceeds_probe_tolerance"
    else:
        finding = "fia_sdpa_consistency_limit_on_tested_hit"
    return dict(
        correctness="DIAGNOSTIC",
        finding=finding,
        issues=issues,
        arms=facts,
        first_difference=first,
        same_donor_kv=donor_agrees,
        same_sampled_qkv=same,
        sample_bad_elements=bad,
        sampled_outputs_bitwise_equal=replay["fia_sdpa"]["bitwise_equal"],
        replay=f"{p.case}-D1/replay.json",
    )


def report(out):
    records = read(out / "references.json")
    cases = {}
    for p in CASES:
        try:
            refs = records[p.case]
            rows = {}
            for label, j in zip(LABELS, refs["jobs"], strict=True):
                raw = read(out / (j["name"] + ".json"))
                if raw["status"] != "PASS":
                    raise ValueError(
                        f"{j['name']}: {raw.get('reason', raw['status'])}; see worker log"
                    )
                if raw["job"] != j or any(
                    raw["identity"][k] != refs["identity"][k] for k in (*IDENTITY, "sha")
                ):
                    raise ValueError(
                        f"{j['name']}: original runtime, card or software stack changed"
                    )
                rows[label] = raw["data"]
            cases[p.case] = compare(p, rows, refs)
        except (KeyError, IndexError, ValueError, OSError, TypeError) as exc:
            cases[p.case] = dict(correctness="DIAGNOSTIC", finding="incomplete", issues=[str(exc)])
    archive = all(
        r["finding"] == "fia_sdpa_consistency_limit_on_tested_hit" for r in cases.values()
    )
    save(
        out / "summary.json", dict(archive_supported=archive, correctness="DIAGNOSTIC", cases=cases)
    )
    print(out / "summary.json", flush=True)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "report"))
    for key in ("controls", "candidate", "checkpoint", "out"):
        parser.add_argument("--" + key, type=Path, required=key == "out")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode == "run":
        if not args.controls or not args.candidate:
            parser.error("run requires --controls and --candidate")
        core, source = args.candidate.resolve(), args.controls.resolve()
        m = read(source / "manifest.json")
        ckpt = (args.checkpoint or Path(m["checkpoint"])).resolve()
        if (
            m["diagnostic_harness"] != "48caa23c4262bc2b34b4c1ac86ded3162de4ba14"
            or m["revisions"]["candidate"] != FINAL
            or git(core, "rev-parse", "HEAD") != FINAL
            or git(core, "status", "--porcelain", "--", "vllm_rlt")
            or fingerprint(ckpt) != m["weights"]
        ):
            parser.error("historical controls, frozen runtime or weights mismatch")
        records = {p.case: prepare(source, p) for p in CASES}
        out.mkdir(parents=True, exist_ok=False)
        save(out / "references.json", records)
        save(
            out / "manifest.json",
            dict(
                revisions=m["revisions"],
                checkpoint=str(ckpt),
                weights=m["weights"],
                harness=git(ROOT, "rev-parse", "HEAD"),
                controls=str(source),
                runtime=str(core),
                argv=sys.argv,
            ),
        )
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(run_lane, out, core, ckpt, r["jobs"]) for r in records.values()
            ]
            for f in futures:
                f.result()
    if not report(out):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
