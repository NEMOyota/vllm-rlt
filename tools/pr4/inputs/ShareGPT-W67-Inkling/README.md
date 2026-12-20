# Inkling W6/W7 公开 ShareGPT 回放包

适用于同轮 Native、F、G2 等固定三循环对照。原始文件来自 [ShareGPT V3 的固定快照](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json)。本次从原始数据重新抽取并核对了此前自有实验的冻结输入。详细版本和 SHA-256 见 provenance.json。

| 负载 | 并发上限 | 正式请求 | 不同输入 | 总输入 Token | 单条长度 |
|---|---:|---:|---:|---:|---:|
| W6 / W7 | 8 / 32 | 64 | 64 | 18,457 | 6–1,016 |
| W6 / W7 | 8 / 32 | 256 | 256 | 64,635 | 4–1,016 |

同一规模两种并发使用完全相同的有序输入。64 条是 256 条的前缀。温度为 0，最多输出 512 Token，允许自然 EOS。实际输出长度、完成率和失败请求需另存。三轮正式测量均使用相同输入。调度先后和返回顺序仍由真实系统决定。

## 复用社区客户端

将 sharegpt-seed0.json 的绝对路径赋给 RLT_SHAREGPT_PATH 即可运行 [社区脚本](https://github.com/InferMatrixLab/vllm-rlt/blob/2e907e76f62188892179c97ac276d5852bf268cc/benchmarks/run-serving.sh)。社区脚本默认每轮 64 请求。文件包含 256 个真实对话的前两轮消息，保留首条原始输入和配对回复。文件内按 vLLM 默认 seed 0 洗牌的逆序排列，确保加载后的顺序与完整源文件的选取一致。请保持 seed 0 和默认洗牌，不要对该文件追加 --disable-shuffle 或自行截取文件前 64 条。

包内 run-w67.sh 沿用同样的客户端参数，支持 64 和 256 两种规模，并指定 --no-oversample。先启用固定版 vLLM 环境，使用已就绪的服务，服务别名为 inkling。该脚本不启动服务，不会选择调度策略。组名只隔离输出目录，已有结果目录会拒绝覆盖。示例在本目录中执行。

```bash
sha256sum -c SHA256SUMS
python verify.py --model /path/to/inkling
DRY_RUN=1 bash run-w67.sh W6 256 F http://localhost:8000 /path/to/inkling
# 服务就绪后运行下列循环。对照组请分别启动对应的服务并更换组名。
for workload in W6 W7; do
  for n in 64 256; do
    bash run-w67.sh "$workload" "$n" F http://localhost:8000 /path/to/inkling
  done
done
```

每轮的 8 次预热遵循固定版 vLLM 客户端。replay.json 供直接按 Token IDs 回放的旧工具使用，其中 prompts 为 256 个有序输入，warm 为额外 8 个预热样本。两种客户端的预热策略有差异，比较各组时请统一客户端。replay.json 不能传给 RLT_SHAREGPT_PATH。

## 离线核验与复建

使用 [vLLM 6b013f5](https://github.com/vllm-project/vllm/blob/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm/benchmarks/datasets/datasets.py#L1343) 和 [Inkling 分词器](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/tree/657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2)。使用 Python 3.11+。单独运行 python verify.py 只核对冻结清单与去重。加 --model 会核对采样器、分词器及实际有序 Token IDs。另加 --source /path/to/ShareGPT_V3_unfiltered_cleaned_split.json 可回读完整来源。需要从头复建时，在独立副本中移走紧凑 JSON 再额外加 --rebuild。

[社区历史报告](https://github.com/InferMatrixLab/vllm-rlt/blob/a44e6e6ed571fea207b441486f4cc3b3597b716e/docs/recipes/inkling2-mini-varloop.md#reproduce-the-benchmarks)中 W6/W7 的输入范围为 16–2,505 Token。固定 vLLM 采样器默认限制 4–1,024 Token。本包是新冻结的公开回放，不能用来宣称复现了历史 402a7edb…77f845e2，也不能视为已核验的历史 256 请求版本。公开报告建议仅附来源、选样方法、版本和哈希，不上传对话或可解码的 Token IDs。
