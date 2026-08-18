import tempfile
import unittest
from pathlib import Path

from backend.cold_start_opt import (
    parse_startup_log,
    prefetch_enabled,
    prefetch_model_shards,
    prefetch_paths,
    read_path_into_page_cache,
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
    _server_command,
)


def write_dummy_file(path: Path, size: int) -> int:
    path.write_bytes(b"\xab" * size)
    return size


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

    def test_prefetch_flag_defaults_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            flag = Path(tmp) / "h3_prefetch_weights"
            self.assertFalse(prefetch_enabled(flag))
            write_prefetch_flag(flag, True)
            self.assertTrue(prefetch_enabled(flag))
            write_prefetch_flag(flag, False)
            self.assertFalse(prefetch_enabled(flag))

    def test_parse_startup_log_extracts_fork_and_component_phases(self) -> None:
        log = """
{"phase": "fork_child_start", "seconds": 0.0, "serving_runtime_inherited": true, "cuda_initialized": false, "pid": 42}
{"phase": "cli_import_done", "seconds": 2.2, "serving_runtime_inherited": true}
Loading pipeline modules...
Starting scheduler process
Initializing CUDA on cuda:0
Memory-aware component load order: ['text_encoder', 'transformer']
Using flashinfer backend for component: text_encoder
Using flashinfer backend for component: transformer
Uvicorn running on http://127.0.0.1:30010
"""
        parsed = parse_startup_log(log)
        self.assertTrue(parsed["serving_runtime_inherited"])
        self.assertFalse(parsed["cuda_initialized_at_fork"])
        self.assertEqual(parsed["child_pid"], 42)
        self.assertEqual(parsed["phases"]["cli_import_done"]["seconds"], 2.2)
        self.assertIn("scheduler_bound", parsed["phases"])
        self.assertIn("cuda_ready", parsed["phases"])
        self.assertIn("load_text_encoder", parsed["phases"])
        self.assertIn("load_transformer", parsed["phases"])
        self.assertIn("health_listen", parsed["phases"])


if __name__ == "__main__":
    unittest.main()
