# 下一账号：从 97.5s 打到约 90s

当前账号额度已尽。B300 容器已停。换账号后不要重做 GPU snapshot 可行性实验，从本文件的基线和未测代码继续。

## 验收口径

- 指标：`volume_load_seconds`（snapshot restore → `/health=200`）
- 目标：约 **90s**
- 不计：B300 排队、`client_wall_seconds`、首次 generate JIT
- 约束：120GB 权重只从 Volume 读；snapshot 只含 CUDA 已初始化的 SGLang/torch（约 5.5 GiB RSS）
- 必须 `modal deploy` 后再测；`modal run` 没有 Memory Snapshot

## 已落地基线（2026-08-18，本账号最后一轮）

数字在 `backend/benchmarks/2026-08-18-gpu-snapshot-baseline.json`。

| 阶段 | restore→healthy | 说明 |
| --- | ---: | --- |
| CPU snapshot + 内层 spawn | 147.41s | spawn 重 import **57.85s** |
| GPU snapshot + 原进程线程 | 104.12s | spawn import **0.02s** |
| 同上 + snap=True 预导入 uvicorn/srt | **97.53s** | 当前基线，差目标 7.5s |

restore 拆解（97.53s）：

| 段 | 秒 |
| --- | ---: |
| `ServerArgs` 解析 / dispatch 前 | **11.04** |
| CUDA init | 0.32 |
| dist init（tp=1，NCCL + 多 GroupCoordinator） | **17.46** |
| text encoder | 22.44 |
| transformer（AdaLN cache on） | 31.13 |
| audio VAE | 2.14 |
| video VAE | 9.31 |
| processor + tokenizer | 1.27 |
| HTTP → health | 0.45 |

架构（已在代码里，换账号部署即可）：

- `H3Worker`：`enable_memory_snapshot=True` + `experimental_options={"enable_gpu_snapshot": True}`
- `snap=True`：import serving runtime、tiny CUDA tensor、预热 `ServerArgs`、**不读 safetensors**
- `snap=False`：`ServerThread` + `install_inprocess_monolithic_launch`（内层 worker 用线程，不用 fork/spawn）
- prefetch + AdaLN cache 保持 on
- 测冷 restore：`PYTHONPATH=. uv run --project backend python -m backend.benchmark_cold_start --mode base --measure-restore`（prefetch / AdaLN 缺 flag 时默认 on，不必再调 setter）

## 换账号后第一刀（代码已写，尚未部署实测）

`snapshot_small_runtime` 已在 `snap=True` 里调用 `_prepare_server_args_from_values`。那 11s 是 snapshot 拍完之后第一次 `from_cli_args`（pipeline config / 模型索引），不是 uvicorn import。

预期：restore 不再付这 11s → **97.5 − 11 ≈ 86s**，进入 90s 量级。

换账号后只做：

1. `python -m backend.bootstrap_modal`（新账号 Volume / 模型）
2. `H3_KEEP_WARM_SECONDS=20 uv run --project backend python -m modal deploy -m backend.modal_app`
3. `PYTHONPATH=. uv run --project backend python -m backend.benchmark_cold_start --mode base --measure-restore`
4. 看 restore 的 `cli_import_done` 是否从 11s 掉到 ~0–1s，以及 `volume_load_seconds` 是否 ≤90

不要再开 GPU snapshot 探针，除非 restore 出现 SIGSEGV 或 `No CUDA GPUs`。

## 若仍高于 90s

按杠杆顺序，不要并行乱打：

1. **确认 11s 已进 snapshot。** 若 `cli_import_done` 仍约 11s，把解析好的 `ServerArgs` 对象直接放进 snapshot（`self.prepared_server_args`），restore 不再 `from_cli_args`。AdaLN 路径在 snap=True 时 Volume 上已有 cache。
2. **dist init ~17s。** 这是 `maybe_init_distributed_environment_and_model_parallel` 的真活（NCCL + 多个 GroupCoordinator），不是 srt import。不要把 process group 打进 GPU snapshot（socket/FD 恢复会坏）。可试：tp=1 用 gloo、关掉 custom allreduce、或给 dist 再加更细计时。不要为这 17s 去 snapshot 权重。
3. **权重串行加载 ~65s**（TE 22 + DiT 31 + VAE 11）。这是 90s 的底板。prefetch 已在 20s 内结束（6.7 GiB/s），不在关键路径。AdaLN 已把 Transformer 从 56s 打到 31s。再抠只能改 SGLang 加载顺序或并发，内存风险大，放最后。

## 不要做

- 不要把 120GB 权重或 `/release_memory_occupation` 的 CPU backup 打进 snapshot
- 不要再 spawn 内层 worker（会把 58s import 加回来）
- 不要在 GPU snapshot restore 之后 fork（CUDA bad-fork）
- 不要把 warmup 加回 `/health`
- 不要为冷启动去换 Diffusers Direct（当前镜像 0.37.0 没有 MiniMax H3 export）
