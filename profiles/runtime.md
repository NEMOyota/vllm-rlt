# Measurement runtime

- Two local H100 SXM GPUs using tensor parallelism. NCCL and CUDA runtime package versions are listed below.
- Host CPU Intel(R) Xeon(R) Platinum 8470
- Python 3.12.3
- Driver Version 595.112.07
- CUDA Version 13.2
- Product Name NVIDIA H100 80GB HBM3
- Product Architecture Hopper
- vLLM revision `6b013f57739fd3d7d3d009921b5391b27825cc49`
- Profiler supplied by the installed PyTorch build through vLLM’s profiler API.

| Package | Observed version |
| --- | --- |
| flashinfer-python | 0.7.6 |
| humming-kernels | 0.1.20 |
| numpy | 2.3.5 |
| nvidia-cuda-cupti | 13.0.85 |
| nvidia-cuda-runtime | 13.0.96 |
| nvidia-nccl-cu13 | 2.30.7 |
| requests | 2.34.2 |
| safetensors | 0.8.0 |
| tokenizers | 0.23.3 |
| torch | 2.14.0 |
| torch_c_dlpack_ext | 0.1.5 |
| torchaudio | 2.11.1 |
| torchcodec | 1.0.0 |
| torchvision | 0.29.2 |
| transformers | 5.24.1 |
| triton | 3.8.0 |
| vllm | 0.35.0rc0 |

## Model file identifiers

~~~text
89650f69a824ff354a3d70476c6eb6e09162ed0f5515d9f6e5f5953a44e87ed7  /opt/rlt-runtime/models/inkling-mini-varloop/config.json
7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6  /opt/rlt-runtime/models/inkling-mini-varloop/tokenizer.json
~~~

The configuration uses BF16 compute and the checkpoint's Inkling quantization. See the [observed parameter and cache types](tables/types.csv). Enumerating model parameters alone cannot describe every packed expert buffer.

## Run controls

[Launch manifest](repro/launches.json) · [Startup and memory](tables/startup.csv) · [Comparison settings](METHODS.md)

The recorded command hash refers to the exact `command.json` in each raw archive. The public copy shortens the per-process absolute trace directory to `./profile`. No model or scheduling options have changed. The local profiler server accepts requests only on loopback. For the original diagnostic request payloads, see the per-arm `start.json` and `request.json` files identified in the source archives. The runner passes `record_shapes`, `with_stack` and `profile_memory` as false for the timing trace and true for the heavy trace.
