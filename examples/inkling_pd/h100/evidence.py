"""Summarize CUPTI memory activity without treating a backend name as fabric proof."""

import json
import sqlite3
from collections import Counter
from pathlib import Path


def summarize(database):
    totals = Counter()
    counts = Counter()
    ipc = {}
    with sqlite3.connect(f"file:{Path(database).resolve()}?mode=ro", uri=True) as db:
        tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMCPY2"):
            if table not in tables:
                continue
            for kind, n, size in db.execute(
                f"select copyKind,count(*),sum(bytes) from {table} group by copyKind"
            ):
                label = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}.get(kind, f"kind-{kind}")
                counts[label] += n
                totals[label] += size
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            if table not in tables or "StringIds" not in tables:
                continue
            for name, n in db.execute(
                f"select s.value,count(*) from {table} t join StringIds s on t.nameId=s.id "
                "where s.value like '%Ipc%MemHandle%' or "
                "s.value like '%ImportFromShareableHandle%' "
                "group by s.value"
            ):
                ipc[name] = ipc.get(name, 0) + n
    return dict(
        memcpy_bytes=dict(totals),
        memcpy_counts=dict(counts),
        ipc_api_calls=ipc,
        database=str(Path(database).name),
        path_verdict="review UCX lanes and NVLink counters",
    )


def save(database):
    result = summarize(database)
    Path(database).with_suffix(".evidence.json").write_text(json.dumps(result, indent=2))
