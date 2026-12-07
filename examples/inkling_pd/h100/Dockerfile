# Context contains src/ (git archive), uv, wheel-*.whl and pinned nixl*.whl.
# BASE_IMAGE supplies pinned CUDA 13 vLLM, Python 3.12, nvcc and the build headers.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG RLT_SOURCE_COMMIT
ENV RLT_SOURCE_COMMIT=${RLT_SOURCE_COMMIT} TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=2
COPY src /opt/inkling-qualification
WORKDIR /opt/inkling-qualification
RUN --network=none --mount=type=bind,source=.,target=/assets \
    /assets/uv pip install --offline --no-deps --python "$(command -v python)" /assets/wheel-*.whl /assets/nixl*-1.5.2-*.whl && \
    /assets/uv pip install --offline --no-deps --no-build-isolation --python "$(command -v python)" . && \
    python -c "from importlib.metadata import version; from nixl import nixl_agent; assert nixl_agent.__module__.startswith('nixl_cu13'); assert version('vllm').split('+')[0] == '0.35.0rc0'; assert version('nixl-cu13') == '1.5.2'"
# Optional collector from NVIDIA's Ubuntu 24.04 CUDA repository.
RUN --network=none --mount=type=bind,source=.,target=/assets \
    if [ -f /assets/nsight-systems.deb ]; then \
      echo "ff51b505d19de5f5dcdbebb6e6203894e8355c47466385c6967b3e3feafdb678  /assets/nsight-systems.deb" | sha256sum -c - && \
      dpkg-deb -x /assets/nsight-systems.deb / && \
      ln -sf /opt/nvidia/nsight-systems/2026.5.2/target-linux-x64/nsys /usr/local/bin/nsys && \
      nsys --version; \
    fi
# Keep the source checkout out of import resolution for the compiled plugin.
WORKDIR /opt
ENTRYPOINT ["python","/opt/inkling-qualification/examples/inkling_pd/h100/run.py"]
