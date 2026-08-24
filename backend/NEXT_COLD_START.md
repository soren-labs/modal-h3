# 可复用冷启动：CPU memory snapshot

验收口径：`volume_load_seconds` = snapshot **restore** → `/health=200`。
首次创建 snapshot 不计分。不要把 fallback 容器的后半段计时当成成绩。

## 这一账号已落地（2026-08-20）

数字在 `backend/benchmarks/2026-08-20-cpu-snapshot-restore.json`。

| 阶段 | restore→healthy | 说明 |
| --- | ---: | --- |
| 旧账号 GPU snapshot | 97.53s | 不可拷到此账号 |
| 此前误报的 59.7s | 无效 | CPU snapshot 创建失败后的 B300 fallback |
| **本账号 CPU snapshot restore** | **65.97s** | `restored_from_snapshot=true`，可复用 |

App：`minimax-h3-fl2va` / `ap-apZ5AvWrwCs4uHak2wICtd`。**不要再 `modal deploy`，不要 `modal app stop`。** 容器可以保持 0。再部署会丢掉 snapshot。

第三次 confirm 落到另一台 B300（另一个 GPU UUID），Modal 按 worker type 又拍了一次 snapshot（154s，不是 restore）。这是平台行为，不推翻第一次 restore。

## 当前代码路径

- 默认 `H3_ENABLE_GPU_SNAPSHOT=0`（GPU snapshot restore 会在 NCCL hang）
- `snap=True`：不 import torch/sglang，不跑 `ServerArgs`
- `snap=False`：清掉 `CUDA_VISIBLE_DEVICES=none`，再初始化 CUDA、import SGLang、从 Volume 读权重
- 权重仍只在 Volume；`/health` 不做 warmup

## 为什么有时 65s、有时 200s

Modal 不会主动给所有机器拍 snapshot。调度器把容器放到某台 worker 上时，若**没有兼容的 snapshot**（CPU flags / 驱动 / runtime 不同），就会当场重拍。官方说明：GPU Function 每种 GPU 大约要 **2–3 个 snapshot** 才覆盖完；snapshot 是 on-demand，不是 deploy 时预生成。

所以：

- **命中**已有 worker type：restore → 约 66s
- **未命中**：重拍 + 完整加载 → 150–200s（还叠加更慢的 Volume 带宽）

`base` 和 `turbo` 是两套参数化池，snapshot **不共享**。

生产解法：部署后（以及每次 `modal deploy` 之后）跑覆盖预热，把 miss 留在预热里：

```bash
# 不要先 deploy。对当前已部署 App 冷启动直到连续命中 restore。
PYTHONPATH=. uv run --project backend python -m backend.warmup_snapshot_coverage \
  --mode base --mode turbo \
  --consecutive-hits 3 \
  --output backend/benchmarks/snapshot-coverage.json
```

无法 100% 保证：Modal 升级 runtime 会 recapture；极少数新 worker type 仍会 miss 一次。那一次之后该 type 就有 snapshot。若要零冷启动，只能 `min_containers=1`（一直占着 B300）。

**不要为了加这段预热去 redeploy worker。** 预热脚本只调已部署的 `H3Worker.readiness`。

```bash
PYTHONPATH=. uv run --project backend python -m backend.benchmark_cold_start \
  --mode base --measure-restore \
  --output backend/benchmarks/cpu-snapshot-restore-repeat.json
```

必须看到日志 `Restoring Function from memory snapshot.`，且 JSON 里 `restored_from_snapshot=true`。
若出现 `Creating CPU memory snapshot`，那是 Modal 在为新 worker type 补拍，不是失败，但那一次不计分。

## 不要做

- 不要把 120GB 权重打进 snapshot
- 不要在 CPU `snap=True` 里 `import torch` / `ServerArgs.from_cli_args` / `torch.cuda.is_available`
- 不要把 warmup 加回 `/health`
- 不要把 fallback 的 59s 写成基线
- 不要为了改文档或本地 benchmark 脚本去 redeploy worker
