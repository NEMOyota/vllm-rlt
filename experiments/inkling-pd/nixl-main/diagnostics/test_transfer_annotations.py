"""Call the pinned vLLM worker's annotation code on genuine P and D scheduler outputs.

CPU only. The recorder stands in for the collection backend and captures the
name passed to its context manager. No CUDA worker is started.
"""

import contextlib
from types import SimpleNamespace
import pytest

from tests.plugin.conftest import scheduler_config_factory  # noqa: F401
from tests.plugin.test_pd_nixl import acknowledge, pair, prepare  # noqa: F401
from vllm.v1.worker.gpu_worker import Worker


class Recorder:
    def __init__(self):
        self.should_annotate = False
        self.steps = 0
        self.names = []
        self.in_context = False

    def step(self):
        self.steps += 1

    @contextlib.contextmanager
    def annotate_context_manager(self, name):
        assert not self.in_context
        self.in_context = True
        self.names.append(name)
        try:
            yield
        finally:
            self.in_context = False


@pytest.mark.parametrize("detailed", [False, True])
def test_annotation_modes(pair, detailed):  # noqa: F811 - pytest fixture
    p, d = pair
    prepare(pair)
    p.schedule()
    controls = (p.schedule(), d.schedule())
    recorder = Recorder()
    worker = SimpleNamespace(
        profiler=None,
        vllm_config=SimpleNamespace(
            profiler_config=SimpleNamespace(detailed_trace_annotation=detailed)
        ),
    )
    for step in controls:
        assert step.kv_connector_metadata is not None
        assert not step.spans and step.total_num_scheduled_tokens == 0
        with Worker.annotate_profile(worker, step):
            pass
    worker.profiler = recorder
    for enabled in (False, True, False, True):
        recorder.should_annotate = enabled
        for control in controls:
            with Worker.annotate_profile(worker, control):
                assert recorder.in_context == enabled
        assert not recorder.in_context
    name = (
        "execute_0_context_0(sq0sk0sqsq0sqsk0)_generation_0(sq0sk0sqsq0sqsk0)"
        if detailed
        else "execute_context_0(0)_generation_0(0)"
    )
    assert recorder.steps == 8 and recorder.names == [name] * 4
    assert p.has_request("source") and d.has_request("dest")
    acknowledge(d, finished_recving={"dest"})
    real = d.schedule()
    with Worker.annotate_profile(worker, real):
        assert recorder.in_context
    assert recorder.names[-1].startswith(
        "execute_1_context_1(sq1sk"
        if detailed
        else "execute_context_1(1)_generation_0(0)"
    )
    assert not recorder.in_context
