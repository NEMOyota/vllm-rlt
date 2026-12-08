"""Qualification-only events from the real scheduler and NIXL bindings."""
import inspect
import json
import os
import time
import uuid
from pathlib import Path
from unittest.mock import patch

def log(event, **data):
    data.update(event=event, ns=time.monotonic_ns(), pid=os.getpid(), role=os.environ["RLT_PD_ROLE"])
    root = Path(os.environ["RLT_QUAL_OUTPUT"])
    with (root / f"events-{os.getpid()}.jsonl").open("a") as f:
        print(json.dumps(data), file=f)


def install_worker(stack, worker, detail):
    wrapper = worker.nixl_wrapper
    handles = {}
    active = {}
    current = {}
    def wrap(obj, name, handler):
        original = getattr(obj, name)
        stack.enter_context(patch.object(obj,name,lambda *a,**kw: handler(original,*a,**kw)))

    def read(fn,*a,**kw):
        params = inspect.signature(fn).bind(*a,**kw).arguments
        current.update(rid=params["request_id"], producer=params["remote_request_id"])
        try:
            return fn(*a,**kw)
        finally:
            current.clear()
    wrap(worker,"_read_blocks",read)
    def notifications(fn):
        result=fn()
        for rid in result: log("notification_observed",rid=rid)
        return result
    wrap(worker,"_get_new_notifs",notifications)

    def prepare(fn, op, lh, local, rh, remote, **kw):
        start=time.monotonic_ns()
        h=fn(op,lh,local,rh,remote,**kw)
        context=dict(current,transfer=uuid.uuid4().hex)
        handles[h]=context
        log("handle",**context,start=start,**(dict(local=list(map(int,local)),remote=list(map(int,remote))) if detail else {}))
        return h
    wrap(wrapper,"make_prepped_xfer",prepare)

    def desc(fn,*a,**kw):
        t=time.monotonic_ns()
        value=fn(*a,**kw)
        log("descriptors",**current,start=t,count=len(value))
        return value
    wrap(worker,"_compute_desc_ids",desc)

    def observed(h,status,sample_start_ns):
        if active.get(h) != status:
            log("state",**handles[h],state=status)
        active[h]=status
        if status=="PROC" and os.getenv("RLT_QUAL_CANCEL_TEST")=="1":
            root=Path(os.environ["RLT_PD_ROOT"])
            marker = root/"arm-cancel"
            tag = marker.read_text() if marker.exists() else ""
            if tag and tag in handles[h].get("rid", ""):
                (root/"native-proc").touch()
                # Independent client records disconnect *before* requesting a new native poll.
                if (root/"client-closed").exists():
                    log("proc_after_close",**handles[h],sample_start_ns=sample_start_ns)
    def submit(fn,h,*a,**kw):
        t=time.monotonic_ns()
        result=fn(h,*a,**kw)
        log("submit",**handles[h],start=t)
        observed(h,result,t)
        return result
    wrap(wrapper,"transfer",submit)
    def poll(fn,h):
        t=time.monotonic_ns()
        status=fn(h)
        observed(h,status,t)
        return status
    wrap(wrapper,"check_xfer_state",poll)
    def telemetry(fn,h):
        stats=fn(h)
        if stats:
            log("telemetry",**handles[h],bytes=stats.totalBytes,count=stats.descCount,
                xfer_us=stats.xferDuration,post_us=stats.postDuration)
        return stats
    wrap(wrapper,"get_xfer_telemetry",telemetry)
    def release(fn,h):
        result=fn(h)
        handles.pop(h,None)
        active.pop(h,None)
        return result
    wrap(wrapper,"release_xfer_handle",release)
    return handles
