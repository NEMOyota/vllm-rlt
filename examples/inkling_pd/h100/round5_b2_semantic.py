"""Read-only semantic inspection of the reviewed H100 Round 5 B2 checkpoint."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from round5_native import analyze

ARCHIVE_SHA256 = "9bd86dc1c38639fc2fae708ce762669f84dd08e1b7ed5c3fc7a7a54b5a88527e"
COLLECTOR = "0f33d61704de1dffc01e11393832b664ae15404e"


class UnsupportedEvidence(ValueError):
    """No reviewed interpretation for this version, layout or observation."""


def same_layout(actual, reference):
    """Check the recorded schema even if the same field disappeared from every wave."""
    if type(actual) is not type(reference):
        return False
    if isinstance(reference, dict):
        if actual.keys() != reference.keys():
            return False
        for key, value in reference.items():
            if key in {"shape", "stride", "type", "dtype"} and actual[key] != value:
                return False
            if not same_layout(actual[key], value):
                return False
        return True
    if isinstance(reference, list):
        return len(actual) == len(reference) and all(map(same_layout, actual, reference))
    return True


def project_step(step, signature):
    """Apply the two-word exception only to the reviewed final single-row decode."""
    plan = step["attention"]["plans"][0]
    fields = plan["fields"]
    metadata = fields["scheduler_metadata"]
    visits = [[v["layer"], v["pass_index"]] for v in step["visits"]]
    consumers = step["attention_consumers"]
    if not (
        step["index"] == 34
        and step["order"] == [6]
        and step["actual"] == step["padded"] == 1
        and fields["num_actual_tokens"]
        == fields["num_decode_tokens"]
        == fields["max_query_len"]
        == 1
        and fields["num_prefill_tokens"] == 0
        and fields["causal"] is True
        and fields["seq_lens"]["values"] == [159]
        and plan["type"] == "vllm.models.inkling2.nvidia.attention.Inkling2AttentionMetadata"
        and metadata["shape"] == [9]
        and metadata["dtype"] == "int32"
        and len(metadata["values"]) == 9
        and all(type(v) is int and -(2**31) <= v < 2**31 for v in metadata["values"])
        and len(visits) == 48
        and [c["visit"] for c in consumers] == visits
        and all(c["event"] == "kernel" and c["kernel"] == "rel_decode_attention" for c in consumers)
    ):
        raise UnsupportedEvidence("unrecognized step 34 layout or attention consumer")
    # analyze() loads independent records for each pass. Only its in-memory
    # comparison signature changes; the trace and the strict pass are read-only.
    words = signature["attention"]["plans"][0]["fields"]["scheduler_metadata"]["values"]
    words[2] = words[6] = 0


def verdict(check):
    try:
        return check()
    except (
        UnsupportedEvidence,
        KeyError,
        IndexError,
        TypeError,
        OSError,
        json.JSONDecodeError,
        BadZipFile,
    ) as exc:
        return {"status": "BLOCKED", "reason": str(exc)}
    except ValueError as exc:
        # Existing native checks raise for inconsistent slots, writes, IDs, etc.
        return {"status": "UNMATCHED_GEOMETRY", "reason": str(exc)}


def semantic_result(folder, reference):
    # This old capture has no standalone FA binary attestation. Bind the
    # exception to its authenticated runtime evidence, including its startup log.
    if (folder.parent / "commit.txt").read_text().strip() != COLLECTOR:
        raise UnsupportedEvidence("unreviewed collector version")
    for name in ("identity.json", "server.log", "geometry-model.json", "waves.json", "launch.json"):
        if (folder / name).read_bytes() != (reference / name).read_bytes():
            raise UnsupportedEvidence(f"unreviewed runtime or case: {name}")

    def workers(directory):
        return [json.loads(line) for line in (directory / "worker.jsonl").read_text().splitlines()]

    trace, original = workers(folder), workers(reference)
    if len(trace) != len(original):
        raise UnsupportedEvidence("incomplete worker observations")
    for step, ref in zip(trace, original, strict=True):
        index, wave = ref["index"], ref["wave"]
        if not same_layout(step, ref) or (step["wave"], step["index"]) != (wave, index):
            raise UnsupportedEvidence(f"{wave} step {index}: unknown or incomplete record layout")
        if step["attention"]["owners"] != ref["attention"]["owners"]:
            raise UnsupportedEvidence(f"{wave} step {index}: unreviewed plan ownership")
        name = ref["tables"]
        if step["tables"] != name:
            raise UnsupportedEvidence(f"{wave} step {index}: table file binding")
        # Compare physical arrays against their OWN archived wave. Allocation
        # numbers across waves are compared under the native relocation rule.
        if folder != reference and (folder / name).read_bytes() != (reference / name).read_bytes():
            with (
                np.load(folder / name, allow_pickle=False) as data,
                np.load(reference / name) as orig,
            ):
                if set(data.files) != set(orig.files):
                    raise UnsupportedEvidence(f"{name}: missing or unknown table")
                for key in orig.files:
                    actual, expected = data[key], orig[key]
                    if (actual.shape, actual.dtype) != (expected.shape, expected.dtype):
                        raise UnsupportedEvidence(f"{name}/{key}: unknown table layout")
                    if actual.tobytes() != expected.tobytes():
                        raise ValueError(f"{name}/{key}: physical block table or writes changed")

    def project(batches, signatures):
        project_step(batches[-1], signatures[-1])

    return analyze(folder, project_wave=project)


def review(archive, attempt=None):
    with archive.open("rb") as stream, TemporaryDirectory(prefix="round5-b2-") as temp:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != ARCHIVE_SHA256:
            raise UnsupportedEvidence(f"unreviewed B2 archive SHA-256: {digest}")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as bundle:
            bundle.extractall(temp, filter="data")
        (reference,) = Path(temp).glob("*/round5-native-*")
        folder = reference if attempt is None else attempt
        return {
            "archive_sha256": digest,
            "strict": verdict(lambda: analyze(folder)),
            "semantic": verdict(lambda: semantic_result(folder, reference)),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="original .tgz (SHA-256 checked before extraction)"
    )
    parser.add_argument(
        "--attempt", type=Path, help="inspect a second unpacked copy of this attempt"
    )
    args = parser.parse_args()
    result = verdict(lambda: review(args.archive, args.attempt))
    print(json.dumps(result, indent=2))
    status = result.get("semantic", result)["status"]
    raise SystemExit({"NATIVE_INPUTS_REPEAT": 0, "UNMATCHED_GEOMETRY": 1, "BLOCKED": 2}[status])
