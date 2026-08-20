import os
import tempfile
import unittest
from pathlib import Path

from backend.flows.generate_video import submit_generate
from backend.jobs.lifecycle import JobPhase, JobStatus, PRESET_TO_MODE
from backend.jobs.store import MemoryJobStore, apply_phase, new_record, set_store


class JobStoreTests(unittest.TestCase):
    def test_phase_advances_status_and_elapsed(self) -> None:
        record = new_record(
            "j1",
            mode="base",
            task="t2va",
            preset_name="base_fast",
            prompt="cats",
            seed=1,
        )
        updated = apply_phase(
            record, JobPhase.worker_restore, extra={"volume_load_seconds": 97.5}
        )
        self.assertEqual(updated["status"], JobStatus.running.value)
        self.assertEqual(updated["phase"], JobPhase.worker_restore.value)
        self.assertEqual(updated["volume_load_seconds"], 97.5)
        self.assertGreaterEqual(updated["events"][-1]["seconds_from_created"], 0)

    def test_memory_store_roundtrip(self) -> None:
        store = MemoryJobStore()
        store.create(new_record("j2", mode="turbo", task="t2va", preset_name="turbo", prompt="x", seed=2))
        store.append("j2", JobPhase.succeeded, extra={"output_path": "jobs/j2/video.mp4"})
        got = store.get("j2")
        self.assertEqual(got["status"], "succeeded")
        self.assertEqual(got["output_path"], "jobs/j2/video.mp4")


class FlowDryRunTests(unittest.TestCase):
    def test_dry_run_t2va_reaches_succeeded(self) -> None:
        store = MemoryJobStore()
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["H3_MEDIA_ROOT"] = tmp
            from backend.modules import media as media_mod

            media_mod.MEDIA_ROOT = Path(tmp)
            record = submit_generate(
                store,
                job_id="dry1",
                prompt="a lantern over a quiet street",
                task="t2va",
                preset_name="base_fast",
                seed=1101,
                first_frame=None,
                last_frame=None,
                first_filename=None,
                last_filename=None,
                dry_run=True,
            )
        self.assertEqual(record["status"], "succeeded")
        self.assertEqual(record["function_call_id"], "dry-run")
        phases = [event["phase"] for event in record["events"]]
        self.assertIn("created", phases)
        self.assertIn("worker_restore", phases)
        self.assertEqual(PRESET_TO_MODE["turbo"], "turbo")

    def test_dry_run_fl2va_saves_frame(self) -> None:
        store = MemoryJobStore()
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["H3_MEDIA_ROOT"] = tmp
            from backend.modules import media as media_mod

            media_mod.MEDIA_ROOT = Path(tmp)
            record = submit_generate(
                store,
                job_id="dry2",
                prompt="same scene",
                task="fl2va",
                preset_name="base_fast",
                seed=3,
                first_frame=b"\x89PNG",
                last_frame=None,
                first_filename="first.png",
                last_filename=None,
                dry_run=True,
            )
            saved = Path(tmp) / record["first_frame"]
            self.assertTrue(saved.is_file())
        self.assertEqual(record["status"], "succeeded")


class ApiHealthTests(unittest.TestCase):
    def test_health_does_not_start_gpu(self) -> None:
        from fastapi.testclient import TestClient

        from backend.api.app import create_app

        client = TestClient(create_app())
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["ok"])
        self.assertFalse(payload["gpu_started"])

    def test_post_dry_run_returns_202(self) -> None:
        from fastapi.testclient import TestClient

        from backend.api.app import create_app

        store = MemoryJobStore()
        set_store(store)
        os.environ["H3_API_DRY_RUN"] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["H3_MEDIA_ROOT"] = tmp
            from backend.modules import media as media_mod

            media_mod.MEDIA_ROOT = Path(tmp)
            client = TestClient(create_app())
            response = client.post(
                "/v1/videos",
                data={
                    "prompt": "three cats with brass instruments",
                    "task": "t2va",
                    "preset_name": "base_fast",
                    "seed": "1101",
                },
            )
        self.assertEqual(response.status_code, 202)
        job_id = response.json()["job_id"]
        status = client.get(f"/v1/videos/{job_id}")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()["status"], "succeeded")
        set_store(None)


if __name__ == "__main__":
    unittest.main()
