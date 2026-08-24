# MiniMax H3 on Modal

把 MiniMax H3（FL2VA）从零部署到 Modal，封装成可调用的 API 服务，并尽量压低冷启动时间。

仓库分两部分：

- `backend/`：Modal 上的 1× B300 Worker。新账号用 `python -m backend.bootstrap_modal` 下载权重、部署 App、构建 AdaLN cache。调用方通过 Modal Class 提交生成任务，不另开 FastAPI。
- `frontend/`：FL2VA 控制台静态原型，尚未接入后端。

冷启动目标是 snapshot restore 到 `/health=200`（`volume_load_seconds`）。120GB 权重只放在 Volume 上。当前默认可复用路径是 **CPU memory snapshot**（`snap=True` 不碰 CUDA，restore 后再初始化 GPU）。旧账号 GPU snapshot 基线约 97.5 秒；新账号以 `backend/benchmarks/` 里最近一次 `--measure-restore` 为准。下一步见 `backend/NEXT_COLD_START.md`。

迭代调试不要反复跑完整冷启动，也不要给 agent 搭 SSH。用持久 Sandbox
短 timeout `exec`：`python -m tools.modal_devbox`，规则见 [`AGENTS.md`](AGENTS.md)。
完整 snapshot 验收只在增量探针通过后再跑。

从零部署与 API 用法见 [`backend/README.md`](backend/README.md)。
