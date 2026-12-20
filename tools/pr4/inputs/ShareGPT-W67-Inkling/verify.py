"""CPU check for the Inkling W6/W7 public replay. Uses the pinned vLLM sampler."""
import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "provenance.json").read_bytes())
COMPACT = ROOT / "sharegpt-seed0.json"


def sha(p):
    with p.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, help="Path to the Inkling tokenizer or checkpoint")
    cli.add_argument("--source", type=Path, help="Optional full ShareGPT V3 source file")
    cli.add_argument("--rebuild", action="store_true", help="Recreate a missing compact JSON from the full source")
    args = cli.parse_args()
    if args.rebuild and not (args.source and args.model):
        cli.error("--rebuild needs --model and --source")
    if args.source and not args.model:
        cli.error("--source needs --model for token verification")
    plan = ROOT / "replay.json"
    check(sha(plan) == META["plan_sha256"], "Frozen token plan changed")
    reference = json.loads(plan.read_bytes())
    expected = reference["prompts"]
    check(len(expected) == 256 and len(reference["warm"]) == 8, "Unexpected plan size")
    check(reference["cap"] == 512 and not reference["ignore_eos"], "Wrong EOS or output cap")
    for n in [64, 256]:
        batch = expected[:n]
        check(hashlib.sha256(packed(batch)).hexdigest() == META["selection"][str(n)]["hash"], "ID hash mismatch")
        check(len(set(map(tuple, batch))) == n, "Duplicate tokenized prompts")
        print(n, "unique token sequences,", sum(map(len, batch)), "input tokens")
    if args.model:
        from vllm.benchmarks.datasets import datasets
        from vllm.tokenizers import get_tokenizer

        check(sha(args.model / "tokenizer.json") == META["tokenizer_sha256"], "Wrong tokenizer revision")
        check(sha(Path(datasets.__file__)) == META["vllm_dataset_sha256"], "Wrong vLLM sampler revision")
        tok = get_tokenizer(str(args.model.resolve()), tokenizer_mode="inkling")

        def sample(data, n, *, historical_warmups=False):
            requests = data.sample(tokenizer=tok, num_requests=n, output_len=512, no_oversample=True)
            check(len(requests) == n, "Dataset does not contain enough eligible requests")
            ids = [tok(s.prompt).input_ids for s in requests]
            ref = expected + reference["warm"] if historical_warmups else expected[:n]
            check(ids == ref, "Token IDs or request order differ")
            check(all(s.expected_output_len == 512 and s.multi_modal_data is None for s in requests), "Non-text or wrong output length")
            return [s.prompt for s in requests]

        if args.source:
            check(sha(args.source) == META["source_sha256"], "Unexpected ShareGPT source")
            data = datasets.ShareGPTDataset(random_seed=0, dataset_path=str(args.source), disable_shuffle=False)
            print("Full source:", len(data.data), "multi-turn conversations")
            selected = sample(data, 264, historical_warmups=True)[:256]
            for n in [64, 256]:
                check(sample(data, n) == selected[:n], "Source selection differs")
            print("Full source: 64/256 prompts and 8 archived warmups match")
            if args.rebuild:
                # Preserve the actual first two turns. Pre-order them so that the
                # standard seed=0 loader's own shuffle reconstructs the original selection.
                rows = []
                for item in data.data:
                    turns = item["conversations"]
                    if turns[0]["value"] == selected[len(rows)]:
                        rows.append({"conversations": [{"from": turn["from"], "value": turn["value"]} for turn in turns[:2]]})
                        if len(rows) == 256:
                            break
                check(len(rows) == 256, "Missing source turns")
                slots = list(range(256))
                random.Random(0).shuffle(slots)
                subset = [None] * 256
                for i, row in zip(slots, rows, strict=True):
                    subset[i] = row
                with COMPACT.open("xb") as out:
                    out.write(json.dumps(subset, ensure_ascii=False, separators=(",", ":")).encode())
            del data
    raw = json.loads(COMPACT.read_bytes())
    check(len(raw) == 256, "Expected 256 ShareGPT entries")
    random.Random(0).shuffle(raw)
    prompts = [r["conversations"][0]["value"] for r in raw]
    check(len(set(prompts)) == 256, "Duplicate text prompts")
    if args.model:
        data = datasets.ShareGPTDataset(random_seed=0, dataset_path=str(COMPACT), disable_shuffle=False)
        for n in [64, 256]:
            check(sample(data, n) == prompts[:n], "Unexpected compact selection")
            if args.source:
                check(prompts[:n] == selected[:n], "Compact/source text mismatch")
            print("PASS: compact JSON,", n, "requests, seed=0, text and token order, no oversampling")
    else:
        print("Basic checks only. Supply --model for pinned vLLM tokenization.")


if __name__ == "__main__":
    main()
