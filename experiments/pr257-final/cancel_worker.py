"""Hold only the diagnostic worker return after a genuine five-row graph submission."""

import json
import os
import time
from pathlib import Path

from plugin_probe import Plugin


class Worker(Plugin):
    def arm_cancel(self):
        from unittest.mock import patch

        from vllm.distributed import get_tp_group

        manager = self.model_runner._loop_cudagraph_manager
        rank = get_tp_group().rank_in_group
        dest = Path(os.environ["QUAL_DATA"])
        original = manager.run
        selected = False

        def observe(variant, step, function, *args, **kwargs):
            nonlocal selected
            spans = step.ordered_spans
            eligible = (
                not selected
                and len(spans) == 5
                and step.op.value == "prelude"
                and all(
                    not s.prefill and "cancelwave" in s.request_id and s.token_start >= 68
                    for s in spans
                )
            )
            result = original(variant, step, function, *args, **kwargs)
            if eligible:
                selected = True
                marker = dest / f"cancel-forward-{rank}.json"
                temp = marker.with_suffix(".tmp")
                temp.write_text(
                    json.dumps(
                        dict(
                            ns=time.monotonic_ns(),
                            live=5,
                            physical=step.num_tokens_after_padding or 5,
                            required=step.requires_tp_replay,
                            rows=[(s.request_id, s.token_start, s.depth) for s in spans],
                        )
                    )
                )
                temp.replace(marker)
                # The normal API cancellation and scheduler are still responsible for the race.
                # Release on real scheduler acceptance or deadline, even if the client disappears.
                deadline = time.monotonic() + 2.0
                while not (dest / "cancel-accepted").exists() and time.monotonic() < deadline:
                    time.sleep(0.005)
            return result

        self._cancel_observer = patch.object(manager, "run", observe)
        self._cancel_observer.start()
        return rank

    def disarm_cancel(self):
        self._cancel_observer.stop()
        return True
