import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from webui import server


class MaskPreviewTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(server, "MASK_PNG_ROOT", str(self.root / "previews")))
        stack.enter_context(patch.object(server, "JOB_HISTORY_FILE", str(self.root / "jobs.json")))
        self.queue = server.SegmentationQueue()

    def job(self, job_id, folder, color):
        path = self.root / folder / "clip.mp4"
        job = server.SegJob(job_id, "video", None, str(path), server._seg_default_config())
        job.status = "done"
        _, frame = cv2.imencode(".png", np.full((16, 16, 4), (*color, 255), dtype=np.uint8))
        job.saved_paths = [server.save_video_frames(str(self.root / f"{job_id}_obj1"), dict.fromkeys(range(3), frame))]
        return job

    def record_encoded_frames(self, job, paths, output_path, **options):
        frames = [tuple(map(int, cv2.imread(path)[0, 0])) for path in paths]
        Path(output_path).write_text(str(frames))

    def test_repair_in_same_named_job_cannot_mix_preview_frames(self):
        first = self.job("j1", "first", (0, 0, 255))
        second = self.job("j2", "second", (255, 0, 0))
        with patch.object(self.queue, "_encode_preview_video", side_effect=self.record_encoded_frames):
            self.queue._generate_preview(second)

        clip = {"index": 0, "frames": [1], "direction": "forward", "status": "pending"}
        second.repair_clips = [clip]
        merged = Path(second.repair_staging_dir()) / "clip00" / "merged"
        merged.mkdir(parents=True)
        cv2.imwrite(str(merged / "00000001.png"), np.full((16, 16, 4), (0, 255, 0, 255), dtype=np.uint8))

        def apply_repair_while_encoding(job, paths, output_path, **options):
            self.queue._apply_repair(second, clip, [0])
            self.record_encoded_frames(job, paths, output_path, **options)

        with patch.object(self.queue, "_encode_preview_video", side_effect=apply_repair_while_encoding):
            self.queue._generate_preview(first)
        self.assertNotEqual(first.preview_mp4_path(), second.preview_mp4_path())
        self.assertNotEqual(first.repair_clip_mp4_path(0), second.repair_clip_mp4_path(0))
        self.assertEqual(Path(first.preview_mp4_path()).read_text(), str([(0, 0, 255)] * 3))
        self.assertEqual(tuple(cv2.imread(str(Path(second.preview_png_dir()) / "00000001.png"))[0, 0]), (0, 255, 0))

    def test_regeneration_encodes_only_frames_from_result_archives(self):
        job = self.job("j1", "first", (0, 0, 255))
        with patch.object(self.queue, "_encode_preview_video", side_effect=self.record_encoded_frames):
            self.queue._generate_preview(job)
            frames = Path(job.preview_png_dir())
            overrides = Path(job.repair_overrides_dir())
            overrides.mkdir(parents=True)
            blue = np.full((16, 16, 4), (255, 0, 0, 255), dtype=np.uint8)
            cv2.imwrite(str(frames / "00000003.png"), blue)
            cv2.imwrite(str(overrides / "00000004.png"), blue)
            cv2.imwrite(str(overrides / "00000001.png"), blue)
            self.queue._generate_preview(job)
        self.assertEqual(sorted(path.name for path in frames.iterdir()), [f"{i:08d}.png" for i in range(3)])
        self.assertEqual(Path(job.preview_mp4_path()).read_text(), str([(0, 0, 255), (255, 0, 0), (0, 0, 255)]))

    def test_failed_encode_preserves_published_preview(self):
        job = self.job("j1", "first", (0, 0, 255))
        with patch.object(self.queue, "_encode_preview_video", side_effect=self.record_encoded_frames):
            self.queue._generate_preview(job)
        preview = Path(job.preview_mp4_path())
        old_video = preview.read_bytes()

        def fail_after_writing(job, paths, output_path, **options):
            Path(output_path).write_bytes(b"incomplete")
            raise OSError("encoding failed")

        with patch.object(self.queue, "_encode_preview_video", side_effect=fail_after_writing):
            with self.assertRaisesRegex(OSError, "encoding failed"):
                self.queue._generate_preview(job)
        self.assertEqual(preview.read_bytes(), old_video)
        self.assertEqual(len(list(Path(job.preview_png_dir()).iterdir())), 3)

    def test_restart_renames_artifact_id_only_preview_directory(self):
        job = self.job("j1", "first", (0, 0, 255))
        old_dir = Path(server.MASK_PNG_ROOT) / ".jobs" / job.artifact_id
        old_dir.mkdir(parents=True)
        (old_dir / "preview.mp4").write_bytes(b"existing preview")
        (old_dir / "repair-0.mp4").write_bytes(b"existing repair")
        Path(server.JOB_HISTORY_FILE).write_text(json.dumps({"jobs": [job.to_storage()]}))

        self.queue._load_history()
        restored = self.queue.get_job(job.job_id)
        self.assertEqual(Path(restored.preview_dir()).name, f"clip_{job.artifact_id}")
        self.assertEqual(restored.to_dict()["preview_status"], "ready")
        self.assertEqual(Path(restored.preview_mp4_path()).read_bytes(), b"existing preview")
        self.assertEqual(Path(restored.repair_clip_mp4_path(0)).read_bytes(), b"existing repair")
        self.assertFalse(old_dir.exists())

    def test_legacy_preview_and_pending_repair_rebuild_from_job_frames(self):
        job = self.job("j1", "first", (0, 0, 255))
        legacy = job.to_storage()
        for key in ("artifact_id", "repair_storage_key", "accepted"):
            del legacy[key]
        Path(server.JOB_HISTORY_FILE).write_text(json.dumps({"jobs": [legacy]}))
        previews = Path(server.MASK_PNG_ROOT)
        stage = previews / ".repair_staging" / "j1"
        merged = stage / "clip00" / "merged"
        merged.mkdir(parents=True)
        (previews / "clip_mask.mp4").write_bytes(b"unattributed old preview")
        (stage / "meta.json").write_text(json.dumps({"clips": [
            {"index": 0, "frames": [1], "direction": "forward", "seed_frame": 0, "status": "pending"},
        ]}))
        cv2.imwrite(str(merged / "00000001.png"), np.full((16, 16, 4), (0, 255, 0, 255), dtype=np.uint8))

        self.queue._load_history()
        restored = self.queue.get_job(job.job_id)
        self.assertEqual(restored.to_dict()["preview_status"], "none")
        with patch.object(self.queue, "_encode_preview_video", side_effect=self.record_encoded_frames):
            self.queue._generate_preview(restored)
        self.assertEqual(Path(restored.preview_mp4_path()).read_text(), str([(0, 0, 255)] * 3))
        self.assertEqual(Path(restored.repair_clip_mp4_path(0)).read_text(), str([(0, 255, 0)]))
