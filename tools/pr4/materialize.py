"""Rebuild two frozen source trees and request plans into a fresh directory."""

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
pins = json.loads((here / "h100/pins.json").read_bytes())
inp = Path("inputs/ShareGPT-W67-Inkling")
meta = json.loads((here / inp / "provenance.json").read_bytes())
P = argparse.ArgumentParser(description=__doc__)
P.add_argument("repo", type=Path, help="Git checkout containing Plugin2 7a4070d")
P.add_argument("output", type=Path, help="Nonexistent destination")
replay = P.add_mutually_exclusive_group()
replay.add_argument("--corpus", type=Path, help="Directory containing the frozen JSON files")
replay.add_argument("--source", type=Path, help="Original ShareGPT V3 file from provenance.json")
P.add_argument("--model", type=Path, help="Inkling checkpoint, required with --source")
args = P.parse_args()
if args.source and not args.model:
    P.error("Provide --model with --source")
if not __debug__:
    raise RuntimeError("Assertions are required for verification")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def command(*args):
    return subprocess.check_output([str(x) for x in args]).decode().strip()


def install_snapshot(directory):
    # No references or worktrees in the caller's Git repo are changed.
    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "objects.git"
        command("git", "init", "--quiet", "--bare", target)

        def git(*arg):
            return command("git", "-C", target, *arg)

        store = command(
            "git", "-C", args.repo, "rev-parse", "--path-format=absolute", "--git-path", "objects"
        )
        (target / "objects/info/alternates").write_text(store + "\n")
        if git("rev-parse", pins["base"] + "^{commit}") != pins["base"]:
            raise ValueError("Missing Plugin2 base revision")
        git("bundle", "verify", here / "series.bundle")
        git("bundle", "unbundle", here / "series.bundle")
        for name, tree in (
            ("combo", "f3219df19d2109c4540d1becd4df86ac75fd3621"),
            ("stack", "9ac2b63bfcdda5e1fd28b23dd63f326fa93a7b96"),
        ):
            ref = pins[name]
            assert git("rev-parse", ref + "^{tree}") == tree
            print(name, ref, tree)
            dst = directory / "versions" / ref
            dst.mkdir(parents=True)
            archive = Path(td) / "runtime.tar"
            git("archive", f"--output={archive}", ref, "vllm_rlt")
            with tarfile.open(archive) as tar:
                tar.extractall(dst, filter="data")
            (dst / "REVISION").write_text(ref + "\n")


def rebuild(src, model, dst):
    from vllm.benchmarks.datasets import datasets
    from vllm.tokenizers import get_tokenizer

    assert digest(src) == meta["source_sha256"]
    assert digest(model / "tokenizer.json") == meta["tokenizer_sha256"]
    assert digest(Path(datasets.__file__)) == meta["vllm_dataset_sha256"]
    tok = get_tokenizer(str(model.resolve()), tokenizer_mode="inkling")
    dataset = datasets.ShareGPTDataset(random_seed=0, dataset_path=str(src), disable_shuffle=False)
    rows = dataset.sample(tokenizer=tok, num_requests=264, output_len=512, no_oversample=True)
    ids = [tok(r.prompt).input_ids for r in rows]
    assert len(ids) == 264 and all(
        r.expected_output_len == 512 and r.multi_modal_data is None for r in rows
    )
    plan = dict(prompts=ids[:256], warm=ids[256:], seed=0, temperature=0, cap=512, ignore_eos=False)
    (dst / "replay.json").write_bytes(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode())
    assert digest(dst / "replay.json") == meta["plan_sha256"]
    del rows, dataset, tok
    subprocess.run(
        [sys.executable, "-B", dst / "verify.py", "--source", src, "--model", model, "--rebuild"],
        check=True,
    )


out = args.output.resolve()
out.mkdir(exist_ok=False, parents=True)
for part in ["plans", "h100", "inputs", "tools"]:
    shutil.copytree(here / part, out / part, ignore=shutil.ignore_patterns("*.gz", "__pycache__"))
for part in ["LICENSE", "NOTICE", "SHA256SUMS"]:
    shutil.copyfile(here / part, out / part)
with gzip.open(here / "h100/waves.json.gz", "rb") as f:
    (out / "h100/waves.json").write_bytes(f.read())
# The frozen runner had two empty lines at EOF. Restore its exact bytes for the manifest.
with (out / "h100/runner.py").open("ab") as runner:
    runner.write(b"\n\n")
install_snapshot(out)
shutil.copyfile(here / "capture_clock.py", out / "capture_clock.py")
if args.corpus:
    for name in ("replay.json", "sharegpt-seed0.json"):
        shutil.copyfile(args.corpus / name, out / inp / name)
elif args.source:
    rebuild(args.source, args.model, out / inp)
missing = []
for line in (out / "SHA256SUMS").read_text().splitlines():
    sha, path = line.split(maxsplit=1)
    if Path(path) == Path("run.sh"):
        continue
    if not (args.corpus or args.source) and Path(path) in [
        inp / "replay.json",
        inp / "sharegpt-seed0.json",
    ]:
        missing.append(path)
        continue
    if digest(out / path) != sha:
        raise ValueError(f"Digest mismatch in {path}")
if missing:
    print("Configuration and synthetic waves verified. Dry run only until the dataset is supplied.")
else:
    print(
        "Verified both code trees, request plans, benchmark scripts, compact dataset and token plan."
    )
