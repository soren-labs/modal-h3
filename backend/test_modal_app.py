import unittest

from backend.modal_app import (
    GPU_COUNT,
    GPU_TYPE,
    PRESETS,
    WORKER_CPU_CORES,
    WORKER_EPHEMERAL_DISK_MIB,
    WORKER_MEMORY_MIB,
    _manifest_payload,
)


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

    def test_manifest_is_pinned(self) -> None:
        manifest = _manifest_payload()
        self.assertEqual(len(manifest["model_revision"]), 40)
        self.assertEqual(len(manifest["lora_revision"]), 40)
        self.assertIn("@sha256:", manifest["sglang_image"])


if __name__ == "__main__":
    unittest.main()
