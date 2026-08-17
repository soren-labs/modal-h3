# MiniMax H3 Modal 后端开发计划

## 1. 目标与实施边界

第一阶段只部署并跑通 MiniMax H3 的 **FL2VA 权重分区**，覆盖：

- T2VA：文本生成带同步音频的视频。
- FL2VA：首帧、尾帧、首尾帧生成带同步音频的视频。
- Base 推理：实际去噪步数允许 `2–100`，默认 `20`。
- Turbo 推理：实际去噪步数允许 `4–12`，默认 `8`。
- 768 像素短边、24fps、4–15 秒、多种宽高比。
- 异步任务、素材上传、状态查询、结果下载、取消和定时清理。

第一阶段不下载或启动 Ref2VA 权重，不支持参考音频、参考视频、V2V 或图片语义参考。这些能力在 FL2VA 单卡 B300 验收通过后进入第二阶段。

本计划当前只作为设计文档保存，不执行分支创建、依赖安装、模型下载或 Modal 部署。

## 2. 分支与目录

正式实施时按以下顺序处理：

1. 在现有 `feature` 分支提交 `frontend/.gitkeep`，保留其作为前端开发分支。
2. 从空的 `main` 创建 `feature/backend`。
3. 后端代码全部放在 `backend/`，包括 Modal App、FastAPI、数据模型、测试、部署脚本和说明。
4. 使用 `uv` 管理本地 Python 环境，通过 `uv run modal ...` 使用现有 `~/.modal.toml` 凭据，不提交任何令牌。

## 3. 第一阶段架构：FL2VA 优先

### Modal 资源

- 一个持久化 Modal App，提供无 GPU 的 FastAPI Web Function。
- 一个参数化 B300 Worker，按 profile 建立独立的自动伸缩池：
  - `fl2va-base`
  - `fl2va-turbo`
- 每个 profile 使用单张 B300、单请求并发、最多一个容器。
- `min_containers=0`，`scaledown_window` 为部署参数，默认推理完成后保留 60 秒再缩容到零。
- 下载视频由无 GPU API 容器完成，不重置 GPU 的缩容计时。

### SGLang 服务

- 固定 SGLang `v0.5.17`，CUDA 13.1 或更高版本。
- 冷启动时在 Worker 内启动本地 `sglang serve`，监听容器内部端口，健康检查通过后才接收推理任务。
- Base profile 使用 `--model-variant fl2va` 和 BF16/FP32 原始权重。
- Turbo profile 在相同分区上加载 Larry Turbo LoRA：
  - 仓库：`larryvrh/MiniMax-H3-Turbo-Lora`
  - 文件：`minimax_h3_turbo_v4_step600_ema.safetensors`
  - LoRA scale：`1.0`
- API 的 `steps` 表示实际去噪次数，内部转换为 `num_inference_steps = steps + 1`。因此 Turbo `steps=8` 传给 SGLang 的值为 `9`。
- Turbo 非 8 步请求允许执行，但任务响应附带“非标准 LoRA 计划，质量未验证”的 warning。

### Modal 存储

- `minimax-h3-models` Volume：永久保存 FL2VA 权重、Turbo LoRA 和编译缓存；Worker 只读挂载。
- `minimax-h3-media` Volume：保存上传素材、任务 manifest 和输出 MP4。
- Modal Dict：保存任务状态、Modal FunctionCall ID、错误、进度和结果元数据。
- FL2VA 验收前不下载 Ref2VA，避免提前占用约 134GB 额外存储。
- 上传素材保留 24 小时，输出保留 7 天；定时清理必须跳过排队或运行中的任务。

### 固定版本

- H3 模型：`MiniMaxAI/MiniMax-H3@42ed227ee7df40d41602854ae760620d6eb651fe`
- Turbo LoRA：`larryvrh/MiniMax-H3-Turbo-Lora@43a74557ac3f6539db8e0f2a959d03feb7a81480`
- SGLang：`v0.5.17`

## 4. 第一阶段 API 契约

所有 `/v1/*` 接口使用 Modal Secret 中的 Bearer Token。浏览器端不得保存该 Token，前端应通过自己的服务端代理调用。

### 端点

| 方法 | 路径 | 行为 |
| --- | --- | --- |
| `GET` | `/health` | 返回 API、Volume 和部署版本状态，不启动 GPU |
| `GET` | `/v1/models/minimax-h3/capabilities` | 返回第一阶段可用任务、宽高比、步数和限制 |
| `POST` | `/v1/assets` | Multipart 上传图片，返回 `asset_id` |
| `DELETE` | `/v1/assets/{asset_id}` | 删除未被运行中任务引用的素材 |
| `POST` | `/v1/videos` | 校验并异步创建任务，返回 `202` |
| `GET` | `/v1/videos/{video_id}` | 查询任务状态和输出元数据 |
| `GET` | `/v1/videos/{video_id}/content?variant=0` | 下载指定 MP4 |
| `GET` | `/v1/videos` | 游标分页查询任务 |
| `DELETE` | `/v1/videos/{video_id}` | 取消未完成任务；已完成任务删除结果 |

### 创建视频请求

```json
{
  "model": "minimax-h3",
  "mode": "turbo",
  "task": "fl2va",
  "prompt": "The supplied frame continues with natural motion.",
  "resolution": "768p",
  "aspect_ratio": "auto",
  "duration_seconds": 5,
  "steps": 8,
  "seed": 1234,
  "outputs": 1,
  "conditions": [
    {
      "asset_id": "asset_01...",
      "type": "image",
      "position": "first"
    }
  ]
}
```

### 校验规则

- `task` 第一阶段只能为 `t2va` 或 `fl2va`。
- `t2va` 必须没有条件素材。
- `fl2va` 必须包含一到两张图片，组合只能为首帧、尾帧或首帧加尾帧。
- `resolution` 固定为 `768p`。
- `aspect_ratio`：`auto | 21:9 | 16:9 | 4:3 | 1:1 | 3:4 | 9:16`。
- `duration_seconds`：`4–15`。
- Base `steps`：`2–100`，默认 `20`。
- Turbo `steps`：`4–12`，默认 `8`。
- `outputs`：`1–10`。
- `seed`：`0` 到有符号 64 位整数上限；未提供时由服务端生成并返回。
- 固定 `flow_shift=12`、`audio_flow_shift=3`、lossless 采样和最高文件输出质量。
- `Idempotency-Key` 相同的重复提交返回原任务，不产生第二次 GPU 推理。

统一错误格式：

```json
{
  "error": {
    "code": "invalid_request",
    "message": "FL2VA requires a first frame, last frame, or both",
    "field": "conditions",
    "retryable": false
  }
}
```

任务状态固定为：`queued | starting | running | succeeded | failed | cancelled`。

## 5. 第一阶段实施顺序

1. 建立 `feature/backend` 和 Python 项目骨架，完成纯本地请求模型与校验测试。
2. 创建 Modal Volume、Dict 和 Secret 定义，实现只下载 FL2VA 与指定 Turbo LoRA 的模型准备任务。
3. 实现 `fl2va-base` 单卡 B300 Worker，启动 SGLang 并完成最小 T2VA 调用。
4. 运行单卡容量门槛测试：4 秒、16:9、Base、20 次实际去噪。
5. 容量门槛通过后，实现 FL2VA 首帧、尾帧、首尾帧请求。
6. 增加 `fl2va-turbo` profile，并验证默认 8 次实际去噪。
7. 实现 FastAPI、Bearer 鉴权、素材上传、异步任务、轮询、取消和下载。
8. 增加定时清理、结构化日志、任务耗时和峰值显存记录。
9. 部署 App，输出稳定 API URL 和前端接入示例。

如果单卡 B300 在第一条 Base 请求中 OOM，则立即停止第一阶段，不自动增加 GPU、不启用 FP8，也不下载 Ref2VA；报告实际峰值与失败阶段，再单独调整方案。

## 6. 第一阶段测试与验收

- 单元测试覆盖请求矩阵、步数 `+1` 转换、首尾帧组合、宽高比、时长、幂等和错误结构。
- API 测试覆盖 `401/404/409/422/429/500`、上传限制、取消、分页和过期清理。
- Modal 端到端用例：
  1. Base T2VA：4 秒、16:9、20 步。
  2. Base 首帧 FL2VA。
  3. Base 尾帧 FL2VA。
  4. Base 首尾帧 FL2VA。
  5. Turbo T2VA：8 步。
  6. Turbo 首帧 FL2VA：8 步。
- 使用 `ffprobe` 验证输出为 MP4、H.264、24fps、768 短边、AAC 双声道 32kHz，并记录对齐后的实际帧数和时长。
- 等待超过默认 60 秒后重新调用，确认 B300 已归零并可从 Volume 冷启动恢复。
- 第一阶段完成标准：T2VA 和全部 FL2VA 组合均可通过统一异步 API 提交、轮询和下载，缩容或重新部署后权重与结果仍在 Modal 存储中。

## 7. 第二阶段：Ref2VA 扩展

只有第一阶段验收通过后才执行：

1. 下载并持久化 Ref2VA 权重。
2. 增加 `ref2va-base` GPU profile。
3. 扩展素材上传至音频和视频。
4. 支持图片参考、音频参考、图片加音频、视频参考和带音轨视频参考。
5. 保持 Ref2VA 仅 Base，不加载 FL2VA Turbo LoRA。
6. 完成参考素材顺序、提示词标签、视频偏移和同步音频测试。

## 8. 依据

- [SGLang MiniMax-H3 支持矩阵](https://docs.sglang.io/docs/sglang-diffusion/compatibility_matrix)
- [SGLang Diffusion OpenAI API](https://docs.sglang.io/docs/sglang-diffusion/api/openai_api)
- [Modal Web Function 与异步轮询](https://modal.com/docs/guide/webhooks)
- [Modal Volume](https://modal.com/docs/guide/volumes)
- [Modal GPU 与 B300](https://modal.com/docs/guide/gpu)

