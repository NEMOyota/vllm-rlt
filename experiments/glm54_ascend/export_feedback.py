"""Export only structured Round 0 evidence. Never copy logs or arbitrary source lines."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import deque
from pathlib import Path

from .native_smoke import PROMPTS, REPEATS
from .worker_probe import ANCHORS, RANKS, summarize_workers, valid_receipt

ENV_LIMIT = 15_000
# Leave room for Markdown delimiters and the operator's notes in a 30 kB message.
TOTAL_LIMIT = 28_000
FRAME = re.compile(
    r'File "(?:[^"]*/)?((?:vllm_rlt|vllm_ascend|vllm|torch_npu|torch|glm54_ascend)/[\w/]+\.py'
    r"|benchmarks/(?:gsm8k|chat_template)\.py)"
    r'", line (\d+), in ([\w<>]+)'
)
ERROR = re.compile(r"\b(\w{1,64}(?:Error|Exception)|Exception|KeyboardInterrupt):")
RANK = re.compile(r"(?:rank[= :]*|Worker_TP)(\d{1,2})\b", re.I)
# vLLM-Ascend's allocator reports its own numbers after device initialization.
# Keep those separate from the pre-launch npu-smi readings.
_DECIMAL = r"\d{1,5}(?:\.\d{1,16})?"
MEMORY_SHORTFALL = re.compile(
    rf"Free memory on device \((?P<free_gib>{_DECIMAL})/(?P<total_gib>{_DECIMAL}) GiB\) "
    rf"on startup is less than desired GPU memory utilization "
    rf"\((?P<utilization>{_DECIMAL}), (?P<requested_gib>{_DECIMAL}) GiB\)"
)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def save(run: Path, data: dict, metrics: dict) -> None:
    tmp = run / ".state.tmp"
    tmp.write_text(json.dumps({"env": data, "metrics": metrics}, allow_nan=False))
    tmp.replace(run / "state.json")


def diagnostic(path: Path) -> dict:
    """Stream even very large logs, retaining bounded frames per rank and failure labels."""
    if not path.is_file():
        return {}
    frames: dict[str, deque] = {}
    result: dict = {}
    with path.open("rb") as log:
        for raw in iter(lambda: log.readline(32768), b""):
            line = ANSI.sub("", raw.decode(errors="replace"))
            match = RANK.search(line)
            rank = match[1] if match else "?"
            stack = frames.setdefault(rank, deque(maxlen=10))
            if "Traceback (most recent call last)" in line:
                stack.clear()
            elif frame := FRAME.search(line):
                stack.append(f"{frame[1][-100:]}:{frame[2]} {frame[3][:60]}")
            elif error := ERROR.search(line):
                item = {"rank": rank, "exception": error[1], "frames": list(stack)}
                result.setdefault("first", item)
                result["last"] = item
            if memory := MEMORY_SHORTFALL.search(line):
                result.setdefault("runtime_memory_shortfall", {"rank": rank, **memory.groupdict()})
            if "out of memory" in line.lower():
                result["oom_seen"] = True
            if code := re.search(r"\b(?:ERR|EI|EZ|E)[0-9]{4,6}\b", line):
                result.setdefault("device_error_code", code[0])
    return result


def valid_banks(group: dict) -> bool:
    layout = group.get("kv_layout", [])
    if len(layout) != 2 or any(g.get("block_sizes") != [128] for g in layout):
        return False
    main, window = layout
    return (
        group.get("kv_dtype") == "int8"
        and group.get("utilization") == 0.96
        and group.get("kv_blocks", 0) > 0
        and main["specs"].get("AscendMLAAttentionSpec") == 78
        and window["specs"].get("Glm54WindowCacheSpec") == 28
        and window["window_sizes"] == [128]
        and window["window_sources"] == list(range(26, 54))
        and group.get("paired_sources") is True
    )


def evidence_gaps(data: dict, metrics: dict) -> list[str]:
    gaps = [
        k for k in ("image_digest", "model_revision", "git_sha", "interfaces") if not data.get(k)
    ]
    if data.get("dirty") is not False:
        gaps.append("checkout_dirty_or_unknown")
    if data.get("unresolved"):
        gaps.append("unresolved_interfaces")
    expected = [(c, r) for c in range(len(PROMPTS)) for r in range(REPEATS)]
    actual = [
        (row["case"], row["repeat"])
        for row in metrics.get("repeats", [])
        if row["first_divergence"] is None
    ]
    if metrics.get("native") != "PASS" or actual != expected:
        gaps.append("incomplete_http_repeats")
    workers = metrics.get("workers", {})
    if metrics.get("schema", 0) >= 3 and not valid_receipt(metrics.get("worker_snapshot", {})):
        gaps.append("missing_live_snapshot")
    if sorted(rank for group in workers.get("groups", []) for rank in group["ranks"]) != RANKS:
        gaps.append("missing_workers")
    for group in workers.get("groups", []):
        issues = []
        if "probe_error" in group:
            issues.append("probe_error")
        if (
            group.get("tp_ep_dp") != [8, 8, 1]
            or group.get("eager") is not True
            or group.get("expert_parallel") is not True
            or group.get("async_scheduling") is not True
            or group.get("chunked_prefill") is not True
            or group.get("prefix_caching") is not False
            or group.get("rlt_imported") is not False
            or group.get("disable_hma") is not False
            or group.get("quantization") != "ascend"
            or group.get("dtype") != "torch.bfloat16"
            or not group.get("lm", "").startswith("vllm_ascend.models.glm54.")
            or not group.get("backbone", "").startswith("vllm_ascend.models.glm54.")
        ):
            issues.append("native_config")
        if not valid_banks(group):
            issues.append("kv_banks")
        pattern = group.get("indexers", "")
        if (
            group.get("boundaries") != [26, 54, 82, 106]
            or len(group.get("gates", [])) != 2
            or len(pattern) != 106
            or pattern[26:83] != "FSSS" * 7 + "S" * 28 + "F"
        ):
            issues.append("layout")
        if (
            group.get("anchor_writers") != list(ANCHORS)
            or group.get("distinct_storage") != len(ANCHORS)
            or group.get("bad_alias_slots") != []
            or group.get("later_skip") is not True
            or group.get("rope_cleared") is not True
            or group.get("anchor_tensors") != ["(2048, 2048) torch.int32 npu"]
        ):
            issues.append("anchor_or_rope")
        gaps.extend(f"{issue}@{group['ranks']}" for issue in issues)
    return gaps


def bounded(text: str, limit: int) -> str:
    data = text.encode()
    suffix = "\n[truncated, review the local copy]\n"
    if len(data) < limit:
        return text
    prefix = data[: limit - len(suffix) - 5].decode(errors="ignore")
    return prefix + ("\n```" if prefix.count("```") % 2 else "") + suffix


def render(data: dict, metrics: dict) -> tuple[dict[str, str], int]:
    status = metrics["status"]
    gaps = evidence_gaps(data, metrics) if status == "COMPLETE" else []
    if status == "COMPLETE":
        status = "INCOMPLETE" if gaps else "PASS"
    code = {"PASS": 0, "DRY_RUN": 0, "PROBE_ONLY": 0, "INCOMPLETE": 2}.get(status, 1)
    summary = {
        **metrics,
        "status": status,
        "exit_code": code,
        "gaps": gaps,
        "git_sha": data.get("git_sha"),
        "image_digest": data.get("image_digest"),
        "model_revision": data.get("model_revision"),
    }
    info = {k: v for k, v in data.items() if k != "interfaces"}
    overview = json.dumps(info, indent=2)
    signatures = "\n".join(data.get("interfaces", ()))
    env = bounded(
        f"# Round 0 environment\n\n```json\n{overview}\n```\n\n"
        f"## Static interfaces\n\n```text\n{signatures}\n```\n",
        ENV_LIMIT,
    )
    report = [
        f"# Round {metrics.get('round', '0')} · {status} · native {metrics['native']}",
        f"Phase {metrics['phase']} · exit {code} · elapsed {metrics.get('elapsed_s', 'N/A')} s",
        f"Git `{data.get('git_sha') or 'N/A'}` · dirty {data.get('dirty')}",
        f"Failure `{metrics.get('failure', 'N/A')}` · gaps {', '.join(gaps) or 'none recorded'}",
        "## Native command (local path and ephemeral API key omitted)",
        "```bash",
        f"export VLLM_PLUGINS={metrics.get('plugins', '')}",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_SERVER_DEV_MODE=0",
        "export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1",
        'export GLM54_ROUND0_RUN="$RUN_DIR"',
        f"export ASCEND_RT_VISIBLE_DEVICES={data['visible']}"
        if "visible" in data
        else "# Device mask unverified",
        metrics.get("command", "N/A"),
        "```",
        "## Greedy repeats vs repeat 0",
        "|case|repeat|tokens|finish|wall s|first mismatch (0-based)|max Δ selected logit|",
        "|---|---|---|---|---|---|---|",
    ]
    for row in metrics.get("repeats", []):
        values = (
            row[k]
            for k in (
                "case",
                "repeat",
                "tokens",
                "finish",
                "request_s",
                "first_divergence",
                "selected_logit_max_abs",
            )
        )
        report.append("|" + "|".join(str(x) if x is not None else "—" for x in values) + "|")
    report.extend(
        [
            "",
            "Only identical prefix tokens are compared. N/A for hidden states, full logits, "
            "poisoning, peak HBM, TTFT, TPOT and throughput. Snapshots use MiB.",
            "## Local diagnostics (exception messages and source omitted)",
            "```json",
            json.dumps(metrics.get("diagnostics", {}), indent=2),
            "```",
        ]
    )
    message = bounded("\n".join(report) + "\n", 5_000)
    budget = TOTAL_LIMIT - len(message.encode()) - len(env.encode())
    encoded = json.dumps(summary, separators=(",", ":"), allow_nan=False)
    if len(encoded) >= budget:
        # JSON uses ensure_ascii. Trim whole optional blocks, never slice a JSON document.
        summary["omitted"] = ["diagnostics", "workers.groups[1:]"]
        summary.pop("diagnostics", None)
        if "workers" in summary:
            workers = summary["workers"]
            summary["workers"] = {**workers, "groups": workers["groups"][:1]}
        encoded = json.dumps(summary, separators=(",", ":"), allow_nan=False)
        if len(encoded) >= budget:
            encoded = json.dumps(
                {"status": status, "exit_code": code, "omitted": "see local state"}
            )
    return {"env_fingerprint.md": env, "report.md": message, "metrics.json": encoded}, code


def audit_workers(run: Path) -> dict:
    """Re-read this run's files without changing its recorded verdict or baseline."""
    state = json.loads((run / "state.json").read_bytes())
    metrics = state["metrics"]
    if metrics.get("round") != "0B" or metrics.get("status") != "COMPLETE":
        raise ValueError("need a completed native 0B run")

    def expand(workers: dict) -> dict:
        return {
            rank: {k: v for k, v in group.items() if k != "ranks"}
            for group in workers["groups"]
            for rank in group["ranks"]
        }

    saved = metrics["workers"]
    current = summarize_workers(run)
    before, after = expand(saved), expand(current)
    return {
        "stored_missing": saved["missing"],
        "file_missing": current["missing"],
        "read_errors": current["read_errors"],
        "changed": [rank for rank, old in before.items() if old != after.get(rank)],
        "file_gaps": evidence_gaps(state["env"], {**metrics, "workers": current}),
    }


def export(run: Path) -> int:
    state = json.loads((run / "state.json").read_bytes())
    metrics = state["metrics"]
    if metrics["status"] in ("INTERRUPTED", "FAIL"):
        metrics["diagnostics"] = {
            p: result
            for p in ("ascend", "server", "controller")
            if (result := diagnostic(run / f"{p}.log"))
        }
    files, code = render(state["env"], metrics)
    target = run / "feedback"
    if target.exists() or target.with_suffix(".md").exists():
        target = Path(tempfile.mkdtemp(prefix="feedback-", dir=run))
    else:
        target.mkdir(mode=0o700)
    for name, text in files.items():
        (target / name).write_bytes(text.encode())
    single = target.with_suffix(".md")
    body = (
        files["report.md"]
        + "\n"
        + files["env_fingerprint.md"]
        + "\n## metrics.json\n\n```json\n"
        + files["metrics.json"]
        + "\n```\n"
    )
    with single.open("xb") as dest:
        size = dest.write(body.encode())
    print(files["report.md"].splitlines()[0])
    print(f"FEEDBACK_DIR={target}\nRETURN_FILE={single}\nFEEDBACK_BYTES={size}")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--audit-workers", action="store_true", help="read-only 0B file check")
    args = parser.parse_args()
    if args.audit_workers:
        print(json.dumps(audit_workers(args.run)))
    else:
        raise SystemExit(export(args.run))
