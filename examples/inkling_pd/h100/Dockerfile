# syntax=docker/dockerfile:1
# Context contains src/ (git archive), uv, wheel-*.whl and nixl_cu13-*.whl.
# BASE_IMAGE supplies pinned CUDA 13 vLLM, Python 3.12, nvcc and the build headers.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG RLT_SOURCE_COMMIT
ENV RLT_SOURCE_COMMIT=${RLT_SOURCE_COMMIT} TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=2
COPY src /opt/inkling-qualification
WORKDIR /opt/inkling-qualification
RUN --network=none --mount=type=bind,source=.,target=/assets \
    /assets/uv pip install --offline --no-deps --python "$(command -v python)" /assets/wheel-*.whl /assets/nixl_cu13-*.whl && \
    /assets/uv pip install --offline --no-deps --no-build-isolation --python "$(command -v python)" . && \
    python -c "from importlib.metadata import version; assert version('vllm').split('+')[0] == '0.35.0rc0'; assert version('nixl-cu13') == '1.5.2'"
ENTRYPOINT ["python","examples/inkling_pd/h100/run.py"]
