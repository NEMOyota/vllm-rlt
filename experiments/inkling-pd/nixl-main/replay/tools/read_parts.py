"""Import known RunPod archive parts into a fresh analysis directory. No network access."""

from pathlib import Path
import argparse
import hashlib
import re
import shutil
import tarfile

EXPECTED = {
    "w2": ["G"],
    "one": list("AFSH"),
    "final": list("HSFAG"),
    "diag": ["audit" + k for k in "GAFSH"],
    "life": ["lifecycle"],
}


def read_sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
        return h.hexdigest()


def verify(path, base, sel=None):
    files = []
    for line in path.read_text().splitlines():
        sha, filename = line.split("  ", 1)
        assert re.fullmatch(r"[0-9a-f]{64}", sha)
        if sel and Path(filename).stem not in sel:
            continue
        dst = base / filename
        assert not Path(filename).is_absolute() and ".." not in Path(filename).parts
        assert dst.is_file() and read_sha(dst) == sha, (filename, "integrity")
        files.append(dst)
    assert files
    return files


def unpack(path, dst):
    dst.mkdir(exist_ok=True, parents=True)
    with tarfile.open(path, mode="r|gz") as arc:
        for info in arc:
            member = Path(info.name)
            if (
                member.is_absolute()
                or ".." in member.parts
                or not (info.isfile() or info.isdir())
            ):
                raise ValueError(info.name)
            dest = dst / member
            if info.isdir():
                dest.mkdir(exist_ok=True, parents=True)
                continue
            dest.parent.mkdir(exist_ok=True, parents=True)
            with arc.extractfile(info) as rd, dest.open("xb") as wr:
                shutil.copyfileobj(rd, wr)


def import_all(src, label, out, archived, perf=False):
    assert __debug__ and re.fullmatch(r"[a-z0-9-]+", label)
    out.mkdir(parents=True, exist_ok=False)
    stages = EXPECTED.copy()
    rerouted = archived and label == "028sri0m6w8x66"
    if rerouted and not perf:
        stages["diag"] = ["auditG", "auditA"]
        stages["life2"] = ["lifecycle"]
        stages["diag2"] = ["auditF", "auditS", "auditH"]
    for suffix, arms in stages.items():
        if perf and suffix in ("diag", "life"):
            continue
        run = label + "-" + suffix
        volume = src / ("pd261-w-" + run) / "parts"
        mirror = src / run / "parts"
        parts = volume if volume.is_dir() else mirror
        unpacked = out / run / "unpacked"
        saved = out / run / "parts"
        saved.mkdir(parents=True)
        for arm in ["base", *arms, "close"]:
            archive = parts / (arm + ".tgz")
            assert verify(parts / (arm + ".tgz.sha256"), parts) == [archive]
            unpack(archive, unpacked)
            verify(unpacked / "archives" / (arm + ".SHA256SUMS"), unpacked)
            (saved / (arm + ".verified")).write_text(read_sha(archive) + "\n")
            print(run, arm, "verified", flush=True)
        expected = 143 if archived and suffix in ("w2", "one") else 0
        if rerouted and suffix == "diag":
            # Only the write to the quota-limited volume failed. All members
            # of the A archive must verify independently on the private mirror.
            expected = 1
        if rerouted and suffix == "life":
            expected = 1
            assert "successor" in (unpacked / "runs/lifecycle/failure.txt").read_text()
        if suffix == "life2" or (suffix == "life" and not rerouted):
            assert (unpacked / "runs/lifecycle/complete.json").is_file()
        if suffix.startswith("diag"):
            for arm in arms:
                view = unpacked / "runs" / arm
                assert (view / "complete.json").is_file() and not (
                    view / "failure.txt"
                ).exists()
                assert len(list(view.glob("profiles/*/*.trace.json.gz"))) == (
                    8 if arm == "auditH" else 16
                )
        assert int((unpacked / "exit.rc").read_text()) == expected
        assert not (unpacked / "processes.txt").read_text().strip()
        kit = out / (suffix + "-kit")
        unpack(unpacked / "kit.tgz", kit)
        verify(kit / "SHA256SUMS", kit)
        if suffix == "diag2":
            assert (kit / "SHA256SUMS").read_bytes() == (
                out / "diag-kit/SHA256SUMS"
            ).read_bytes()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "src",
        type=Path,
        help="RunPod results or the directory with the mirrored run subfolders",
    )
    p.add_argument("label")
    p.add_argument("out", type=Path, help="New, empty analysis directory")
    p.add_argument(
        "--archived",
        action="store_true",
        help="Use for the original interrupted jobs only",
    )
    p.add_argument(
        "--perf", action="store_true", help="Skip diagnostic and lifecycle data"
    )
    a = p.parse_args()
    import_all(a.src, a.label, a.out, a.archived, a.perf)
