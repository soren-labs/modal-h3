import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from backend.cold_start_opt import (
    account_adaln_skip,
    adaln_cache_enabled,
    adaln_cache_filename,
    inventory_compile_cache,
    parse_startup_log,
    prefetch_enabled,
    prefetch_model_shards,
    prefetch_paths,
    read_path_into_page_cache,
    write_adaln_cache_flag,
    write_prefetch_flag,
)
from backend.modal_app import (
    COMPILE_VOLUME_NAME,
    GPU_COUNT,
    GPU_TYPE,
    PRESETS,
    WORKER_CPU_CORES,
    WORKER_EPHEMERAL_DISK_MIB,
    WORKER_MEMORY_MIB,
    _manifest_payload,
    _modal_container_id,
    _plan7_benchmark_fields,
    _server_command,
)
from backend.startup_instrumentation import emit_phase


def write_dummy_file(path: Path, size: int) -> int:
    path.write_bytes(b"\xab" * size)
    return size


def write_safetensors_stub(path: Path, tensors: dict[str, int]) -> None:
    offset = 0
    header: dict[str, object] = {}
    for name, nbytes in tensors.items():
        header[name] = {
            "dtype": "BF16",
            "shape": [nbytes // 2],
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    encoded = json.dumps(header).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(len(encoded).to_bytes(8, "little"))
        handle.write(encoded)
        handle.write(b"\x00" * offset)


class ConfigurationTests(unittest.TestCase):
    def test_presets_are_fixed(self) -> None:
        self.assertEqual(PRESETS["base_reference"].num_inference_steps, 50)
        self.assertEqual(PRESETS["base_fast"].num_inference_steps, 21)
        self.assertEqual(PRESETS["turbo"].num_inference_steps, 9)
        self.assertEqual(PRESETS["turbo"].mode, "turbo")
        for preset in PRESETS.values():
            self.assertEqual(preset.short_edge, 768)
            self.assertEqual(preset.duration_seconds, 5.0)
            self.assertEqual(preset.flow_shift, 12.0)
            self.assertEqual(preset.audio_flow_shift, 3.0)

    def test_single_b300_resources(self) -> None:
        self.assertEqual(GPU_TYPE, "B300")
        self.assertEqual(GPU_COUNT, 1)
        self.assertEqual(WORKER_CPU_CORES, 32.0)
        self.assertGreaterEqual(WORKER_MEMORY_MIB, 256 * 1024)
        self.assertEqual(WORKER_EPHEMERAL_DISK_MIB, 512 * 1024)
        self.assertEqual(COMPILE_VOLUME_NAME, "minimax-h3-compile-cache")

    def test_base_worker_does_not_pay_lora_startup(self) -> None:
        base = _server_command("base")
        turbo = _server_command("turbo")
        self.assertIn("--warmup-mode", base)
        self.assertEqual(base[base.index("--warmup-mode") + 1], "off")
        self.assertNotIn("--warmup-steps", base)
        self.assertIn("--direct-gpu-weight-loading", base)
        self.assertNotIn("--lora-path", base)
        self.assertIn("--lora-path", turbo)
        self.assertIn("--lora-merge-mode", turbo)

    def test_manifest_is_pinned(self) -> None:
        manifest = _manifest_payload()
        self.assertEqual(len(manifest["model_revision"]), 40)
        self.assertEqual(len(manifest["lora_revision"]), 40)
        self.assertIn("@sha256:", manifest["sglang_image"])


class ColdStartOptTests(unittest.TestCase):
    def test_prefetch_reads_files_and_discards_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shard.safetensors"
            payload = write_dummy_file(path, 1024 * 128)
            read = read_path_into_page_cache(path, chunk_size=4096)
            self.assertEqual(read, payload)

    def test_prefetch_paths_is_concurrent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sizes = [
                write_dummy_file(Path(tmp) / f"part-{index}.safetensors", 32 * 1024)
                for index in range(8)
            ]
            paths = list(Path(tmp).glob("*.safetensors"))
            result = prefetch_paths(paths, workers=4, chunk_size=4096)
            self.assertEqual(result["files"], 8)
            self.assertEqual(result["bytes_read"], sum(sizes))
            self.assertEqual(result["errors"], [])
            self.assertGreaterEqual(result["seconds"], 0)

    def test_prefetch_model_shards_only_reads_safetensors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_root = Path(tmp) / "MiniMax-H3"
            transformer = model_root / "FL2VA" / "transformer"
            transformer.mkdir(parents=True)
            (transformer / "notes.txt").write_text("ignore")
            write_dummy_file(transformer / "model-00001.safetensors", 4096)
            result = prefetch_model_shards(
                model_root, workers=2, components=("transformer",)
            )
            self.assertEqual(result["files"], 1)
            self.assertEqual(result["bytes_read"], 4096)
            self.assertEqual(result["components"]["transformer"]["files"], 1)

    def test_prefetch_flag_defaults_on(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            flag = Path(tmp) / "h3_prefetch_weights"
            self.assertTrue(prefetch_enabled(flag))
            self.assertTrue(prefetch_enabled(None))
            write_prefetch_flag(flag, False)
            self.assertFalse(prefetch_enabled(flag))
            write_prefetch_flag(flag, True)
            self.assertTrue(prefetch_enabled(flag))

    def test_adaln_cache_flag_and_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            flag = Path(tmp) / "h3_adaln_cache"
            self.assertTrue(adaln_cache_enabled(flag))
            self.assertTrue(adaln_cache_enabled(None))
            write_adaln_cache_flag(flag, False)
            self.assertFalse(adaln_cache_enabled(flag))
            write_adaln_cache_flag(flag, True)
            self.assertTrue(adaln_cache_enabled(flag))
        self.assertEqual(
            adaln_cache_filename(21, "t2va"),
            "minimax-h3-fl2va-adaln-t2va-21step.safetensors",
        )

    def test_parse_startup_log_keeps_json_phases_and_ignores_server_args(self) -> None:
        log = """
{"phase": "fork_child_start", "seconds": 0.0, "serving_runtime_inherited": true, "cuda_initialized": false, "pid": 42}
{"phase": "cli_import_done", "seconds": 2.2, "serving_runtime_inherited": true}
{"phase": "spawn_import_done", "seconds": 48.1, "serving_runtime_inherited": false}
{"phase": "load_text_encoder_done", "seconds": 70.0, "component": "text_encoder"}
[08-18 06:41:00] server_args: {"model_path": "/models/MiniMax-H3", "component_attention_backends": {}, "cache_dir": "/tmp", "text_encoder": "FL2VA/text_encoder"}
Loading pipeline modules...
Starting scheduler process
Memory-aware component load order: ['text_encoder', 'transformer']
Uvicorn running on http://127.0.0.1:30010
"""
        parsed = parse_startup_log(log)
        self.assertTrue(parsed["serving_runtime_inherited"])
        self.assertFalse(parsed["cuda_initialized_at_fork"])
        self.assertEqual(parsed["child_pid"], 42)
        self.assertEqual(parsed["phases"]["cli_import_done"]["seconds"], 2.2)
        self.assertEqual(parsed["phases"]["spawn_import_done"]["seconds"], 48.1)
        self.assertEqual(parsed["phases"]["load_text_encoder_done"]["seconds"], 70.0)
        self.assertEqual(parsed["phases"]["load_text_encoder_done"]["source"], "json")
        self.assertIn("scheduler_bound", parsed["phases"])
        self.assertIn("load_order", parsed["phases"])
        self.assertIn("health_listen", parsed["phases"])
        self.assertNotIn("load_text_encoder", parsed["phases"])
        self.assertIn("startup_gaps", parsed)

    def test_explain_startup_gaps_uses_wall_clock_ts(self) -> None:
        from backend.cold_start_opt import explain_startup_gaps

        parsed = {
            "phases": {
                "dispatch_launch": {"ts": 1000.0},
                "inner_process_start": {"ts": 1004.5},
                "spawn_child_start": {"ts": 1079.5},
                "init_device_and_model_done": {"ts": 1157.7},
                "http_server_start": {"ts": 1158.0},
                "health_ready": {"ts": 1158.2},
            }
        }
        gaps = explain_startup_gaps(parsed)
        self.assertAlmostEqual(
            gaps["gaps"]["inner_process_start_to_spawn_child"], 75.0
        )
        self.assertAlmostEqual(gaps["gaps"]["spawn_child_to_pipeline_done"], 78.2)
        self.assertEqual(gaps["largest_gap"], "spawn_child_to_pipeline_done")

    def test_server_thread_captures_errors(self) -> None:
        from backend.startup_instrumentation import ServerThread

        def _boom() -> None:
            raise RuntimeError("server failed")

        server = ServerThread(target=_boom, name="boom")
        server.start()
        server.join(timeout=2)
        self.assertFalse(server.is_alive())
        self.assertEqual(server.exitcode, 1)
        self.assertIsInstance(server.error, RuntimeError)

    def test_h3worker_cpu_memory_snapshot_by_default(self) -> None:
        import inspect
        import os

        from backend import modal_app as modal_app_mod
        from backend.modal_app import ENABLE_GPU_SNAPSHOT as gpu_snapshot_flag
        from backend.modal_app import _clear_cpu_snapshot_cuda_env

        module_source = inspect.getsource(modal_app_mod)
        class_index = module_source.index("class H3Worker")
        decorator = module_source[max(0, class_index - 900) : class_index]
        self.assertIn("enable_memory_snapshot=True", decorator)
        self.assertIn("enable_gpu_snapshot", decorator)
        self.assertFalse(gpu_snapshot_flag)
        self.assertIn("_revive_cuda_after_cpu_snapshot", module_source)
        self.assertIn("_clear_cpu_snapshot_cuda_env", module_source)
        self.assertIn("restored_from_snapshot", module_source)
        self.assertIn("ServerThread(", module_source)
        self.assertIn("install_inprocess_monolithic_launch", module_source)
        self.assertIn("_prepare_server_args_from_values", module_source)
        self.assertNotIn("class SnapshotProbe", module_source)
        self.assertNotIn("class GpuRuntimeSnapshotProbe", module_source)

        old_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
        old_nv = os.environ.get("NVIDIA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = "none"
            os.environ["NVIDIA_VISIBLE_DEVICES"] = "void"
            report = _clear_cpu_snapshot_cuda_env()
            self.assertIsNone(os.environ.get("CUDA_VISIBLE_DEVICES"))
            self.assertIsNone(os.environ.get("NVIDIA_VISIBLE_DEVICES"))
            self.assertEqual(report["before"]["CUDA_VISIBLE_DEVICES"], "none")
        finally:
            if old_cuda is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda
            if old_nv is None:
                os.environ.pop("NVIDIA_VISIBLE_DEVICES", None)
            else:
                os.environ["NVIDIA_VISIBLE_DEVICES"] = old_nv

    def test_account_adaln_skip_counts_projection_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            transformer = Path(tmp) / "FL2VA" / "transformer"
            transformer.mkdir(parents=True)
            write_safetensors_stub(
                transformer / "model-00001.safetensors",
                {
                    "blocks.0.attn.weight": 1000,
                    "blocks.0.adaln_proj.linear.weight": 4000,
                    "blocks.0.adaln_proj.linear.bias": 40,
                },
            )
            write_safetensors_stub(
                transformer / "model-00002.safetensors",
                {
                    "blocks.1.adaln_proj.linear.weight": 2000,
                    "blocks.1.adaln_proj.linear.bias": 20,
                },
            )
            (transformer / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "blocks.0.attn.weight": "model-00001.safetensors",
                            "blocks.0.adaln_proj.linear.weight": "model-00001.safetensors",
                        }
                    }
                )
            )
            result = account_adaln_skip(Path(tmp))
            self.assertEqual(result["skipped_bytes"], 6060)
            self.assertEqual(result["kept_bytes"], 1000)
            self.assertEqual(result["fully_skipped_files"], 1)
            self.assertFalse(result["meets_build_threshold"])

    def test_inventory_compile_cache_counts_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inductor = root / "inductor"
            inductor.mkdir()
            (inductor / "kernel.pyc").write_bytes(b"abc")
            (root / "minimax-h3-fl2va-adaln-t2va-21step.safetensors").write_bytes(b"x")
            result = inventory_compile_cache(root)
            self.assertEqual(result["directories"]["inductor"]["files"], 1)
            self.assertEqual(result["total_files"], 1)
            self.assertEqual(
                result["adaln_cache_files"],
                ["minimax-h3-fl2va-adaln-t2va-21step.safetensors"],
            )
            self.assertFalse(result["likely_cold_jit"])

    def test_instrumented_worker_target_is_picklable(self) -> None:
        import pickle

        from backend.startup_instrumentation import instrumented_run_scheduler_process

        restored = pickle.loads(pickle.dumps(instrumented_run_scheduler_process))
        self.assertEqual(restored.__name__, "instrumented_run_scheduler_process")
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "startup.log"
            import backend.startup_instrumentation as inst

            original = inst.SGLANG_STARTUP_LOG
            inst.SGLANG_STARTUP_LOG = log
            try:
                emit_phase("spawn_child_start", seconds=0.0, pid=7)
            finally:
                inst.SGLANG_STARTUP_LOG = original
            payload = json.loads(log.read_text().splitlines()[0])
            self.assertEqual(payload["phase"], "spawn_child_start")
            self.assertEqual(payload["pid"], 7)


class SnapshotCoverageTests(unittest.TestCase):
    def test_classify_boot_hit_vs_miss(self) -> None:
        from backend.warmup_snapshot_coverage import classify_boot, gpu_fingerprint

        self.assertEqual(
            classify_boot({"healthy": True, "restored_from_snapshot": True}),
            "hit",
        )
        self.assertEqual(
            classify_boot({"healthy": True, "restored_from_snapshot": False}),
            "miss",
        )
        self.assertEqual(classify_boot({"healthy": False}), "failed")
        self.assertEqual(
            gpu_fingerprint(
                {
                    "snapshot_runtime": {
                        "cuda": {
                            "cpu_snapshot_env": {
                                "after": {"NVIDIA_VISIBLE_DEVICES": "GPU-abc"}
                            }
                        }
                    }
                }
            ),
            "GPU-abc",
        )


class Plan7BenchmarkRecordTests(unittest.TestCase):
    def _fields(self, **overrides: object) -> dict:
        payload = {
            "container": None,
            "gpu_name": None,
            "gpu_uuid": None,
            "peak_gpu_memory_gib": None,
            "first_frame_path": None,
            "last_frame_path": None,
            "sglang_status": None,
        }
        payload.update(overrides)
        return _plan7_benchmark_fields(**payload)

    def test_required_keys_present(self) -> None:
        record = self._fields()
        self.assertEqual(
            set(record),
            {
                "container",
                "gpu",
                "peak_gpu_memory_gib",
                "input_hashes",
                "sglang_timings",
            },
        )
        self.assertEqual(set(record["gpu"]), {"name", "uuid"})
        self.assertEqual(set(record["input_hashes"]), {"first_frame", "last_frame"})
        self.assertEqual(
            set(record["sglang_timings"]),
            {"denoise_seconds", "decode_seconds", "source"},
        )

    def test_identical_bytes_same_sha256(self) -> None:
        payload = b"\x00\x01\x02" * 64
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.png"
            last = Path(tmp) / "last.png"
            first.write_bytes(payload)
            last.write_bytes(payload)
            record = self._fields(first_frame_path=first, last_frame_path=last)
        digest = hashlib.sha256(payload).hexdigest()
        self.assertEqual(record["input_hashes"]["first_frame"], digest)
        self.assertEqual(record["input_hashes"]["last_frame"], digest)
        self.assertEqual(
            record["input_hashes"]["first_frame"],
            record["input_hashes"]["last_frame"],
        )

    def test_missing_frames_are_none_hashes(self) -> None:
        record = self._fields()
        self.assertIsNone(record["input_hashes"]["first_frame"])
        self.assertIsNone(record["input_hashes"]["last_frame"])

    def test_status_without_timings_marks_source_missing(self) -> None:
        record = self._fields(sglang_status={"status": "completed", "id": "vid-1"})
        self.assertIsNone(record["sglang_timings"]["denoise_seconds"])
        self.assertIsNone(record["sglang_timings"]["decode_seconds"])
        self.assertEqual(record["sglang_timings"]["source"], "sglang_status_missing")

    def test_status_with_timings_extracts_seconds(self) -> None:
        record = self._fields(
            sglang_status={
                "status": "completed",
                "denoise_time": 12.5,
                "decode_time": 3.25,
            }
        )
        self.assertEqual(record["sglang_timings"]["denoise_seconds"], 12.5)
        self.assertEqual(record["sglang_timings"]["decode_seconds"], 3.25)
        self.assertEqual(record["sglang_timings"]["source"], "sglang_status")
        nested = self._fields(
            sglang_status={
                "metrics": {"timings": {"denoise_seconds": 1.0, "decode_seconds": 2.0}}
            }
        )
        self.assertEqual(nested["sglang_timings"]["denoise_seconds"], 1.0)
        self.assertEqual(nested["sglang_timings"]["decode_seconds"], 2.0)
        self.assertEqual(nested["sglang_timings"]["source"], "sglang_status")

    def test_container_env_fallback(self) -> None:
        old_task = os.environ.get("MODAL_TASK_ID")
        old_container = os.environ.get("MODAL_CONTAINER_ID")
        try:
            os.environ.pop("MODAL_TASK_ID", None)
            os.environ.pop("MODAL_CONTAINER_ID", None)
            self.assertIsNone(_modal_container_id())
            os.environ["MODAL_CONTAINER_ID"] = "ctr-1"
            self.assertEqual(_modal_container_id(), "ctr-1")
            os.environ["MODAL_TASK_ID"] = "task-9"
            self.assertEqual(_modal_container_id(), "task-9")
        finally:
            if old_task is None:
                os.environ.pop("MODAL_TASK_ID", None)
            else:
                os.environ["MODAL_TASK_ID"] = old_task
            if old_container is None:
                os.environ.pop("MODAL_CONTAINER_ID", None)
            else:
                os.environ["MODAL_CONTAINER_ID"] = old_container


if __name__ == "__main__":
    unittest.main()
