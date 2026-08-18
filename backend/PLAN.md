# MiniMax H3 Modal 后端第一版计划

## 1. 第一版目标

第一版先把问题收敛为：

> 在 Modal 上使用单张 B300 和一份 FL2VA 权重，可靠跑通 MiniMax H3 Base 与 Turbo，并将 Base 的 snapshot 冷启动争取压到 3 分钟以内。

第一轮实测（2026-08-17）：Base 恢复后启动从 630.61 秒降至
310.31 秒，下降 50.8%，但尚未达到 180 秒。轻量 CPU snapshot 构建
67.65 秒且不含权重；SGLang warmup 已关闭，Base 不加载 LoRA，并启用
Volume 到 GPU 的直接权重加载。下一轮必须针对约 163 秒的 SGLang
CLI/import/scheduler 固定开销做 direct Diffusers A/B，不能通过扩大 snapshot
来掩盖该开销。

第二轮无 GPU 验证（2026-08-17）：定位并修复程序化启动 SGLang 时
`--model-path` 被丢弃的问题（`prepare_server_args()` 依赖 `sys.argv`
判断显式参数，fork 子进程里 `sys.argv` 是 Modal 入口，必须手动标记
显式参数名）。CPU 容器实测：完整 serving runtime 深度导入约 25-61 秒，
配置解析约 2.2 秒，fork 子进程确认继承已导入模块且 CUDA 未初始化。
部署 `SnapshotProbe` 后验证内存快照：首次调用（含构建快照）约 161 秒，
第二次恢复后调用约 0.6 秒，`serving_runtime_preloaded=true`，
`cuda_initialized=false`。这些结果证明深度导入可通过 CPU memory snapshot
与 fork 复用，理论上能把 SGLang 的固定 import/CLI 开销从每次冷启动中
消除。尚未执行 GPU 全流程验证，B300 端到端冷启动优化待测。

第三轮（2026-08-18）：在不把 120GB 权重打进 snapshot 的前提下，落地 fork
分阶段计时、Volume 并行预取，以及 Direct 路径的 CPU 可行性，再部署后启动
一次 B300 A/B（只跑 `readiness`，不出片）。

CPU Volume IO（8 核 / 32GiB 容器，无 GPU）：

- Transformer 13 个分片、66.28 GiB，1 线程冷读 265.88 秒（0.23 GiB/s）
- 同文件 8 / 16 线程分别为 2.73 秒和 1.57 秒，但这是 page cache 已热，不能
  当作远程 Volume 峰值
- 全部 FL2VA 29 个分片、144.02 GiB，16 线程 93.03 秒（1.44 GiB/s）；其中
  Transformer 已热，新增约 78 GiB 组件读盘仍在 1–2 GiB/s 量级

CPU Direct 路径（pinned SGLang nightly，无 GPU，不构造 pipeline）：

- `sglang serve` / `launch_server`：会提到 scheduler 并 `Process()` 拉起子进程
- `DiffGenerator.from_pretrained(local_mode=True)`：会 `_start_local_server_if_needed()`，
  本地 server 同样 `Process()`，**不能**当成 63 秒 Scheduler 税的替代
- `diffusers.ModularPipeline` 可导入（0.37.0），import 后 `cuda_initialized=false`，
  且不走 SGLang scheduler；但当前镜像 **没有 MiniMax H3 export**，不能直接
  `from_pretrained(..., workflow="fl2va")`

代码：`H3Worker` restore 后与 SGLang fork **并行**预取 safetensors 到 page cache；
开关是 compile-cache Volume 上的 `h3_prefetch_weights`（避免拆成两个 GPU 池）。
`readiness` 现在返回 `fork_restore`、`startup_phases`、`prefetch_stats`。

GPU 上第一次把内层 SGLang worker 也 `fork` 会触发
`Cannot re-initialize CUDA in forked subprocess`。已改为：外层 Modal→SGLang
server 仍 fork 以继承 import，内层 `sglang-diffusionWorker` 用 `spawn`。

B300 A/B（2026-08-18，只跑 `readiness`，测完已停容器）：

| 调用 | 条件 | restore→healthy | CLI/import | 客户端 wall |
| --- | --- | ---: | ---: | ---: |
| 1 | 新建 snapshot + prefetch off | 219.23s | 8.79s | 498.68s（含 snapshot 141.87s 与调度） |
| 2 | snapshot restore + prefetch on | **174.94s** | 5.04s | 197.19s（含调度） |

- 两次 `serving_runtime_inherited=true`。原先约 100s 的 CLI/import 降到 5–9s。
- prefetch 在 B300 上 16 线程读完 144.02 GiB / 29 个分片，用时 34.05s（3.94 GiB/s），
  与 SGLang 启动重叠。
- restore→healthy **174.94s ≤ 180s**。本轮停在 fork + prefetch，**不做 Direct Diffusers**。
- 客户端 wall 仍约 197s，多出来的是 B300 调度/restore，不计入 180s 验收口径。

第四轮（2026-08-18）：Worker JSON 阶段计时、spawn vs forkserver CPU 探针、
AdaLN skip 会计，以及一次 B300：restore→healthy + 两次 `base_fast` generate，
再做 AdaLN cache on 对照。测完已停容器。

CPU：

- spawn 重 import `launch_server`：**22.62s**，`cuda_initialized=false`
- forkserver 预加载后子进程 import：**~0s**，模块已在 `sys.modules`，
  `cuda_initialized=false`（CUDA-safe）
- Transformer AdaLN 可跳过 **24.29 GiB / 102 tensors**（约 39%），阈值 20 GiB，
  因此构建了 t2va/21-step cache（55.6s，388 MiB）
- RunAI：`SafetensorsStreamer()` 无 concurrency 参数；`key_filter` 会关掉
  streamer；流式 tensor 默认 `clone().detach()`
- compile-cache：CUDA 约 968 MiB / 84 文件，Inductor 空，首次请求会付 JIT

B300（prefetch 保持开）：

| 条件 | restore→healthy | Transformer | 首次 generate | 第二次 generate |
| --- | ---: | ---: | ---: | ---: |
| AdaLN cache off | 169.97s | 56.44s（RunAI） | 181.14s | **58.29s** |
| AdaLN cache on | **157.95s** | **32.45s**（无 RunAI） | 157.00s（新容器再付 JIT） | — |

- Worker JSON 已能拆出 CUDA ~0.9s、dist ~8–9s、TE ~19s、VAE ~1.4+9.8s。
- 内层 worker 实际继承了 serving runtime（`spawn_import_done` ≈ 0s），
  因为 `launch_server` 在 snapshot 里已经 import，`mp.Process` 仍是 fork；
  只要父进程尚未 CUDA init，这就能工作。
- 首次 `base_fast` 比第二次慢约 **123s**（181 vs 58）；差值是 JIT/图捕获，
  不计入 180s 口径。产出 MP4 为 1344×768、24fps、AAC 32kHz 立体声。
- AdaLN cache 把 Transformer 从 56s 降到 32s，restore 再快约 12s。开关在
  compile-cache Volume 的 `h3_adaln_cache`；测完标志为 on。
- 不把 warmup 加回 `/health`。不 snapshot 120GB 权重。

第五轮（2026-08-18）：证实 CPU snapshot 的 torch 不能给 GPU 用；B300 上
**GPU snapshot 只保存 CUDA 已初始化的 SGLang/torch、不含权重**可行。
`H3Worker` 改为 restore 后原进程线程跑 SGLang。基线 restore→healthy
**97.53s**（目标 90s）。账号额度用尽，下一刀见 `backend/NEXT_COLD_START.md`
与 `backend/benchmarks/2026-08-18-gpu-snapshot-baseline.json`。容器已停。

现状（整理后）：App `minimax-h3-fl2va` 只保留 `prepare_models` /
`verify_models` / `verify_runtime` / `build_adaln_cache` / `H3Worker`。
prefetch 与 AdaLN 在 Volume flag 缺失时默认 on。对外 API 是
`modal.Cls.from_name("minimax-h3-fl2va", "H3Worker")` 的 `readiness` /
`generate`。不要对本账号 `modal deploy`（会作废现有 GPU snapshot）。
换新账号从零部署：`python -m backend.bootstrap_modal`。

第一版分为两个连续里程碑：

- **Phase 0：推理验证。** 不做公开 FastAPI，只通过 `modal run` 调用 Worker 完成标准基准和 FL2VA 测试。
- **Phase 1a：极薄 API。** Phase 0 通过后，再增加提交、查询、取消和下载接口。

明确延后：Ref2VA、参考音频、参考视频、V2V、素材注册表、Modal Dict、任务历史、分页、幂等、自动清理、多输出和任意步数。

## 2. 仓库状态与代码边界

- 当前后端开发分支为 `backend-feature`。
- `backend-feature` 只包含 `backend/`；前端代码只存在于 `feature` 分支的 `frontend/`。
- Phase 0 预计仅需要以下职责模块：
  - 模型准备：下载并校验 FL2VA 与 Turbo LoRA。
  - `H3Worker`：管理单 B300 和本地 SGLang 生命周期。
  - Smoke/benchmark：执行固定测试并记录指标。
- 使用 `uv` 管理本地环境，通过 `uv run modal ...` 使用现有 `~/.modal.toml` 凭据。
- 不在仓库中保存 Modal、API 或 Hugging Face 密钥。
- `python -m backend.bootstrap_modal` 是新 Modal 账号的唯一 bootstrap
  入口：认证检查、Volume 创建、runtime 校验、固定 revision 下载、模型
  校验、App 部署、源码归档、AdaLN cache 构建必须按顺序完成。AdaLN 会申请
  一张 B300；只需准备 Volume 时加 `--skip-adaln-cache`。只有显式
  `--with-readiness` 才测量 restore→healthy。

## 3. Phase 0 架构

```text
modal run / smoke cases
          │
          ▼
  H3Worker(mode=base|turbo)
          │
       1× B300
          │
 小文件 CPU Snapshot 恢复
          │
 SGLang + MiniMax-H3 FL2VA
          │
       ┌──────┴──────┐
       │             │
 Base 独立池     Turbo 独立池
 不构造 LoRA     dynamic LoRA
       └──┬──┘
          │
       MP4 输出
          │
  minimax-h3-media Volume
```

### 参数化 Worker 与 Snapshot

- `H3Worker` 使用 `mode=base|turbo` 参数形成两个独立自动伸缩池，每个池均为 `max_containers=1`、`min_containers=0`。
- Base 启动命令完全不传 LoRA 参数，避免每次冷启动转换 266 层；Turbo 继续使用 dynamic LoRA，离线 merge 留到 parity test 后处理。
- `@modal.enter(snap=True)` 保存 Python 依赖导入、CUDA 小上下文和运行时元数据；禁止读取 safetensors 或把 120GB 权重打进 snapshot。GPU snapshot（`enable_gpu_snapshot`）下允许 `torch.cuda` 初始化。
- `@modal.enter(snap=False)` 恢复后才从只读模型 Volume 加载权重并启动 SGLang，健康检查通过后才接受请求。内层 worker 必须在原进程线程里跑，不能 fork/spawn。
- 完整权重 GPU snapshot 已排除。窄 GPU snapshot（CUDA 运行时、无权重）已在 B300 上验证，见 `backend/NEXT_COLD_START.md`。
- 使用独立 `minimax-h3-compile-cache` Volume 持久化 SGLang、CUDA、Triton、TorchInductor 和 FlashInfer 缓存。
- snapshot 基准必须调用已部署 App；`modal run` 的临时 App 不支持 Memory Snapshot，不能作为验收数据。

### 固定运行版本

- SGLang：`v0.5.17`。
- CUDA：B300 要求的 13.1 或更高版本。
- H3：`MiniMaxAI/MiniMax-H3@42ed227ee7df40d41602854ae760620d6eb651fe`。
- Turbo LoRA：`larryvrh/MiniMax-H3-Turbo-Lora@43a74557ac3f6539db8e0f2a959d03feb7a81480`。
- LoRA 文件：`minimax_h3_turbo_v4_step600_ema.safetensors`。
- 第一版保持 BF16/FP32 Base，不启用 FP8、FSDP 或 `quality=high`；第一轮冷启动优化使用轻量 CPU snapshot 和持久化小文件编译缓存。

## 4. 模型 Volume

第一阶段只准备根模型索引、FL2VA 分区和 Larry LoRA，不下载 Ref2VA 或旧版重复权重。

目标目录：

```text
/models/MiniMax-H3/
├── model_index.json
└── FL2VA/
    ├── model_index.json
    ├── processor/
    ├── tokenizer/
    ├── text_encoder/
    ├── transformer/
    ├── video_vae/
    └── audio_vae/

/models/loras/minimax-h3-turbo/
└── minimax_h3_turbo_v4_step600_ema.safetensors
```

SGLang 必须从模型根目录启动：

```text
--model-path /models/MiniMax-H3
--model-variant fl2va
```

禁止将 `--model-path` 指向 `/models/MiniMax-H3/FL2VA`；权重分区映射由 SGLang 的 `--model-variant` 处理。

Modal 存储：

- `minimax-h3-models`：永久保存模型、LoRA 和必要缓存，Worker 只读挂载。
- `minimax-h3-media`：保存 Phase 0 输入图片、输出 MP4 和 benchmark JSON。
- `minimax-h3-compile-cache`：保存跨冷启动复用的编译产物。
- Phase 0 不创建 Modal Dict，也不实现自动 TTL 清理。

模型准备任务必须：

1. 使用固定 revision 和 allow-pattern 下载所需文件。
2. 在临时目录完成后再原子移动到最终目录，避免半下载状态被 Worker 读取。
3. 校验必要索引和权重文件存在后再 `Volume.commit()`。
4. 重复执行时能够识别已完成 revision，不重复下载。

## 5. 推理 preset

Phase 0 不开放任意参数空间，只实现固定 preset：

| Preset | 用途 | SGLang 参数 |
| --- | --- | --- |
| `base_reference` | 官方参考基准和容量门槛 | Base、`num_inference_steps=50`、5 秒、1344×768、24fps |
| `base_fast` | 内部探索性生产候选 | Base、20 次实际去噪，内部 sigma 点数为 21 |
| `turbo` | 第一版 Turbo | Larry LoRA、8 次实际去噪，内部 `num_inference_steps=9` |

所有 preset 固定：

- `outputs=1`
- `flow_shift=12`
- `audio_flow_shift=3`
- lossless 原始路径
- 最高文件输出质量
- 单一明确 seed；未提供时生成 seed 并写入结果元数据

Phase 0 的目标不是验证所有时长和比例，而是先让官方参考形状成为 ground truth。参数化时长、宽高比和高级步数在 Phase 1b 以后开放。

## 6. Phase 0 执行顺序

### Gate A：环境与权重

1. 构建固定版本的 Modal Image，确认 B300、CUDA、PyTorch、SGLang 和 FFmpeg 版本。
2. 只下载 `model_index.json`、`FL2VA/**` 和指定 Larry LoRA 到模型 Volume。
3. 在无 GPU 函数中校验目录结构、revision、文件总量和关键索引。

### Gate B：单卡标准基准

启动单个 B300 Worker，首先运行最接近 SGLang 官方 workload 的 T2VA：

```text
task: t2va
size: 1344×768
duration: 约 5 秒
fps: 24
num_inference_steps: 50
flow_shift: 12
audio_flow_shift: 3
outputs: 1
```

这是容量和正确性门槛。若 OOM、启动失败或输出损坏，立即停止，不自动增加 GPU、不启用 FP8、不降低步数，也不下载 Ref2VA。

### Gate C：FL2VA 与 Turbo

Gate B 通过后，按顺序执行：

1. Base 首帧 FL2VA，保持 5 秒/50 inference steps。
2. Turbo T2VA，8 次实际去噪。
3. Turbo 首帧 FL2VA，8 次实际去噪。
4. `base_fast` T2VA，20 次实际去噪，作为内部质量与速度对照。

尾帧和首尾帧组合在 Phase 1a 前补测，但不阻塞最初的单卡可行性结论。

## 7. 指标与验收

每次运行写入一个 JSON benchmark record，至少包含：

- Modal container ID、GPU 型号和版本 revision。
- 容器调度/启动时间。
- Python 与 SGLang 初始化时间。
- 模型权重加载时间。
- SGLang ready 时间。
- 推理总时间、SGLang denoise/decode 时间。
- 峰值 GPU 显存、CPU 内存和临时磁盘使用量。
- 请求 preset、task、prompt hash、seed、输入媒体 hash。
- 输出路径、文件大小、SHA-256。
- `ffprobe` 得到的 codec、尺寸、帧数、fps、时长、音频 codec、采样率和声道数。

Phase 0 通过标准：

- 单 B300 成功完成 `base_reference` T2VA。
- Base 首帧 FL2VA、Turbo T2VA、Turbo 首帧 FL2VA 均成功。
- 输出为 MP4/H.264、24fps、768 短边，并包含 AAC 双声道 32kHz 音频。
- Base Worker 不加载 LoRA；Turbo Worker 只接受 Turbo preset，两个池不共享可变 LoRA 状态。
- 同 seed、同 preset 的重复请求行为可复现到 SGLang 能保证的范围。
- 记录一次冷启动和至少一次同容器 warm inference。

### Keep-warm 决策

不在代码中写死 60 秒。使用部署环境变量：

```text
H3_KEEP_WARM_SECONDS
```

Phase 0 测试时显式传值。完成 cold/warm benchmark 后，根据“权重加载成本、相邻调用间隔、B300 空闲费用”确定正式默认值并写回部署说明。GPU Memory Snapshot 不作为权重加载优化方案，因为它不能消除从 Volume 读取大模型权重的主要时间。

## 8. Phase 1a：极薄 API

只有 Phase 0 验收通过后才实现。

### API 原则

- Modal `FunctionCall` 本身就是任务系统。
- `video_id` 直接等于 `FunctionCall.object_id`。
- 不创建 Modal Dict、不复制一套任务状态机、不实现任务列表或分页。
- API 使用 Modal Secret 中的 Bearer Token；前端通过自己的服务端代理调用。

### 最小端点

| 方法 | 路径 | 行为 |
| --- | --- | --- |
| `GET` | `/health` | 返回 API 和固定版本，不启动 GPU |
| `POST` | `/v1/videos` | 保存本次可选首/尾帧并调用 `H3Worker.generate.spawn()`，返回 `202` |
| `GET` | `/v1/videos/{video_id}` | 使用 `FunctionCall.from_id().get(timeout=0)` 返回 pending、succeeded 或 failed |
| `DELETE` | `/v1/videos/{video_id}` | 调用 `FunctionCall.cancel()` |
| `GET` | `/v1/videos/{video_id}/content` | 成功后从 media Volume 流式返回 MP4 |

### 第一版请求面

- `mode` 只允许 `base | turbo`。
- `task` 只允许 `t2va | fl2va`。
- `base` 映射到已验收的 Base preset；`turbo` 固定为 Larry 8 次实际去噪。
- `outputs` 固定为 1，不接收自定义 steps。
- FL2VA 通过同一个 multipart 请求直接上传首帧和/或尾帧，不建立独立 asset registry。
- 请求返回相对状态 URL 和内容 URL。
- FunctionCall 查询有效期与 Modal 的 7 天结果保留窗口对齐；更长历史以后再引入持久任务索引。

## 9. 后续阶段

### Phase 1b：产品参数和任务管理

在真实前端需求出现后再增加：

- 时长和宽高比选择。
- Base/Turbo 高级 steps。
- 多输出。
- Asset registry、Modal Dict、任务历史、分页和幂等。
- 输入 24 小时、结果 7 天的定时清理。
- 更详细的 queued/starting/running 进度。

### Phase 2：Ref2VA

在 FL2VA 产品路径稳定后：

1. 下载并持久化 Ref2VA 分区。
2. 新增独立 `ref2va-base` Worker；不加载 FL2VA Turbo LoRA。
3. 增加图片语义参考、音频参考、视频参考和 V2V。
4. 验证条件顺序、提示词标签、视频偏移和同步音轨。

## 10. 依据

- [SGLang MiniMax-H3 部署与 LoRA 文档](https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3)
- [SGLang MiniMax-H3 支持矩阵](https://docs.sglang.io/docs/sglang-diffusion/compatibility_matrix)
- [MiniMax H3 Hugging Face 仓库](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- [Modal 模型权重存储](https://modal.com/docs/guide/model-weights)
- [Modal 异步 Job 模式](https://modal.com/docs/guide/job-queue)
- [Modal Memory Snapshots](https://modal.com/docs/guide/memory-snapshots)
