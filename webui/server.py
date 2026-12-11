#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Muggled SAM Web UI

A single-file, dependency-free (Python stdlib only) HTTP server served on port
8765 (bound to 0.0.0.0 so any IP can connect). The page has two tabs, both
kept mounted so switching between them never loses state:

  * Prompt Authoring  - reproduces the functionality and command-line
    parameters of `save_prompts_run_video.py`:
      - `--input_video xxx.mp4` is replaced by an interactive "Open" button
        that lets the user browse and pick a file on the server running this page.
      - A "Save" button saves `./tracking_states/<video_stem>.pt` (repo root)
        (in the script this happened automatically when the window closed).

  * Video Segmentation  - a queued background runner that reproduces
    `load_prompts_run_video.py` (single video) and `load_prompts_run_dir.py`
    (a folder of .mp4 files). Each job applies a saved tracking-state (.pt)
    file to a video and reports live per-frame progress. Jobs run one at a
    time on a worker thread; the model is loaded once and reused per batch.

Run from the repository root:
    python webui/server.py
then open http://<host>:8765/ in a browser (from any machine on the network).

The server re-uses the exact model & helper code from the `muggled_sam`
package (make_sam_from_state_dict, SAMVideoObjectResults, make_tracking_state,
FrameCompositing, get_contours_from_mask, ReversibleLoopingVideoReader, ...)
and follows the scripts' per-frame logic (prompt encode -> generate_masks /
step_video_masking, recording, buffer saving with ffmpeg/tar fallback) so
results match the originals.
"""

# ---------------------------------------------------------------------------------------------------------------------
# %% Imports (standard library only for the web layer; model deps come from the repo)

import argparse
import base64
import io
import json
import os
import os.path as osp
import re
import sys
import shutil
import tarfile
import tempfile
import threading
import time
import traceback
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from uuid import NAMESPACE_URL, uuid4, uuid5

# Make the `muggled_sam` package (repo root = parent of this folder) importable
_REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from muggled_sam.make_sam import make_sam_from_state_dict  # noqa: E402
from muggled_sam.demo_helpers.ui.video import (  # noqa: E402
    ReversibleLoopingVideoReader,
    create_VideoCapture,
)
from muggled_sam.demo_helpers.ui.helpers.images import (  # noqa: E402
    FrameCompositing,
    CheckerPattern,
    get_image_hw_for_max_side_length,
)
from muggled_sam.demo_helpers.shared_ui_layout import (  # noqa: E402
    BaseUIControl,
    make_hires_mask_uint8,
)
from muggled_sam.demo_helpers.misc import (  # noqa: E402
    PeriodicVRAMReport,
    make_device_config,
    get_default_device_string,
)
from muggled_sam.demo_helpers.contours import get_contours_from_mask, pixelize_contours  # noqa: E402
from muggled_sam.demo_helpers.video_data_storage import SAMVideoObjectResults, SAMVideoBuffer  # noqa: E402
from muggled_sam.demo_helpers.video_prompt_state import (  # noqa: E402
    get_exclusion_buffers,
    make_tracking_state,
    unpack_tracking_state,
)
from muggled_sam.demo_helpers.saving import save_video_frames, get_save_name  # noqa: E402
from muggled_sam.demo_helpers.ffmpeg import (  # noqa: E402
    get_default_ffmpeg_command,
    verify_ffmpeg_path,
    save_video_stream,
)
from muggled_sam.demo_helpers.history_keeper import HistoryKeeper  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# %% Defaults (mirroring the argparse defaults in save_prompts_run_video.py)

DEFAULT_PORT = 8765
DEFAULT_HOST = "0.0.0.0"  # any IP can connect

DEFAULT_IMAGE_PATH = None
DEFAULT_MODEL_PATH = None
DEFAULT_DISPLAY_SIZE = 900
DEFAULT_BASE_SIZE = 2048
DEFAULT_MAX_MEMORY_HISTORY = 6
DEFAULT_MAX_POINTER_HISTORY = 15
DEFAULT_NUM_OBJECT_BUFFERS = 4
NUM_EXCLUSION_BUFFERS = 4
DEFAULT_OBJECT_SCORE_THRESHOLD = 0.0
DEFAULT_BG_COLOR_HEX = "ff00ff00"
DEFAULT_FFMPEG = get_default_ffmpeg_command()
# Preview MP4 writing must remain ordered and single-writer, but PNG I/O and
# per-frame white-background conversion can overlap with it.
PREVIEW_IO_WORKERS = 8
PREVIEW_IO_PREFETCH = 16

# Relative paths are resolved against the repo root so that `./model_weights/sam3.pt`
# works even if the server is launched from elsewhere. Tracking states are saved
# to <repo_root>/tracking_states/<video_stem>.pt (folder created on demand),
# e.g. clip.mp4 -> tracking_states/clip.pt (webcam -> tracking_states/webcam.pt).
DEFAULT_MODEL_FILE = osp.join(_REPO_ROOT, "model_weights", "sam3.pt")
STATE_SAVE_DIR = osp.join(_REPO_ROOT, "tracking_states")
# 'Upload video dir' destination: <repo_root>/videos/<picked folder name>/...
UPLOAD_ROOT = osp.join(_REPO_ROOT, "videos")
_UPLOAD_LOCK = threading.Lock()
# Mask preview / accept layout (mirrors check_generated_masks.py, but the
# generated frames stay in generated_mask_videos/ until Accept is pressed):
#   generated mask frames : <repo>/generated_mask_videos/.jobs/<video_name>_<artifact_id>/frames/*.png
#   preview mp4           : <repo>/generated_mask_videos/.jobs/<video_name>_<artifact_id>/preview.mp4
#   accepted frames       : <repo>/videos/<garment>/<video_stem>/*.png
MASK_PNG_ROOT = osp.join(_REPO_ROOT, "generated_mask_videos")
VIDEOS_DEST_ROOT = osp.join(_REPO_ROOT, "videos")
# Repair previews contain exactly the requested A/B range.  Keeping this as
# a named value makes the status metadata and encoder follow the same rule.
REPAIR_CLIP_PAD = 0
# Raw segmentation results (tars / ffmpeg mp4s) written by the queue
SAVED_FRAMES_DIR = osp.join(_REPO_ROOT, "saved_images", "run_video")
# Finished segmentation jobs are persisted here so the task list survives
# server restarts (removed only when the user clears finished jobs).
JOB_HISTORY_FILE = osp.join(osp.dirname(osp.abspath(__file__)), "seg_job_history.json")


def _validate_upload_dirname(name):
    """Single, safe path component for the picked folder (no traversal)."""
    name = str(name or "").strip()
    if not name or name in (".", "..") or len(name) > 128:
        raise ValueError(f"Invalid upload folder name: {name!r}")
    if "/" in name or "\\" in name or "\0" in name:
        raise ValueError(f"Invalid upload folder name: {name!r}")
    return name


def _validate_upload_relpath(rel):
    """Relative file path inside the picked folder (no traversal/abs paths)."""
    rel = str(rel or "").replace("\\", "/").strip().lstrip("/")
    if not rel or len(rel) > 512 or "\0" in rel:
        raise ValueError(f"Invalid upload file path: {rel!r}")
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid upload file path: {rel!r}")
    return "/".join(parts)

VIDEO_EXTS = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg",
    ".wmv", ".flv", ".3gp", ".3g2", ".asf", ".ogv", ".ts", ".mxf",
}


# ---------------------------------------------------------------------------------------------------------------------
# %% Helper data types (copied from save_prompts_run_video.py)


@dataclass
class MaskResults:
    """Storage for (per-object) displayable masking results"""

    preds: torch.Tensor
    idx: int = 0
    objscore: float = 0.0

    @classmethod
    def create(cls, mask_predictions, mask_index=1, object_score=0.0):
        """Helper used to create an empty instance of mask results"""
        empty_predictions = torch.full_like(mask_predictions, -7)
        return cls(empty_predictions, mask_index, object_score)

    def clear(self):
        self.preds = torch.zeros_like(self.preds)
        self.objscore = 0.0
        return self

    def update(self, mask_predictions, mask_index, object_score=None):
        if mask_predictions is not None:
            self.preds = mask_predictions
        if mask_index is not None:
            self.idx = mask_index
        if object_score is not None:
            self.objscore = object_score
        return self


@dataclass
class SaveBufferData:
    """Storage for (per-object) encoded png save data"""

    png_per_frame_dict: dict = field(default_factory=dict)
    bytes_per_frame_dict: dict = field(default_factory=dict)
    total_bytes: int = 0

    @classmethod
    def create(cls):
        """Helper used to create an empty instance of save buffer data"""
        return cls({}, {}, 0)

    def clear(self):
        self.png_per_frame_dict = {}
        self.bytes_per_frame_dict = {}
        self.total_bytes = 0
        return self


# ---------------------------------------------------------------------------------------------------------------------
# %% Image encoding helpers


def b64_jpeg(image_bgr, quality=90):
    """Encode a BGR numpy image to a base64 JPEG string."""
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        ok, buf = cv2.imencode(".jpg", image_bgr)
    return base64.b64encode(buf.tobytes()).decode("ascii")


def b64_png_gray(image_gray, max_side_length=None):
    """Encode a single-channel numpy image to a base64 PNG string.

    If max_side_length is given, the image is downscaled so that its longest
    side matches it, preserving the original aspect ratio.
    """
    if max_side_length is not None:
        img_h, img_w = image_gray.shape[0:2]
        longest = max(img_h, img_w)
        if longest > max_side_length:
            scale = max_side_length / longest
            new_w = max(1, int(round(img_w * scale)))
            new_h = max(1, int(round(img_h * scale)))
            image_gray = cv2.resize(image_gray, dsize=(new_w, new_h), interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", image_gray)
    return base64.b64encode(buf.tobytes()).decode("ascii")


def scale_to_max_side(image_bgr, max_side_length):
    """Scale an image so its longest side matches max_side_length (aspect preserved)."""
    img_h, img_w = image_bgr.shape[0:2]
    if max(img_h, img_w) <= max_side_length:
        return image_bgr
    out_h, out_w = get_image_hw_for_max_side_length(image_bgr, max_side_length)
    return cv2.resize(image_bgr, dsize=(out_w, out_h))


# ---------------------------------------------------------------------------------------------------------------------
# %% Session


class Session:
    """
    Holds all model + video + per-object state.

    The method names follow the script's flow:
      open()            -> script setup (model load, video open, initial encode)
      _refresh_display  -> PAUSED state (generate_masks / display-only tracking step)
      advance_and_track -> TRACKING state (per-object step_video_masking + recording)
      store_prompt      -> 'Store Prompt' button
      save_state        -> the Save button (torch.save of make_tracking_state output)
    """

    def __init__(self):
        self.lock = threading.RLock()

        # Config (mirrors the argparse fields of save_prompts_run_video.py)
        self.cfg = {
            "image_path": DEFAULT_IMAGE_PATH,      # -i (kept for parity; unused for videos)
            "model_path": DEFAULT_MODEL_PATH,      # -m
            "display_size": DEFAULT_DISPLAY_SIZE,  # -s
            "device": get_default_device_string(),  # -d
            "use_float32": False,                  # -f32
            "use_aspect_ratio": True,              # -ar
            "base_size_px": DEFAULT_BASE_SIZE,     # -b
            "num_buffers": DEFAULT_NUM_OBJECT_BUFFERS,  # -n
            "max_memories": DEFAULT_MAX_MEMORY_HISTORY,
            "max_pointers": DEFAULT_MAX_POINTER_HISTORY,
            "keep_bad_objscores": False,
            "keep_history_on_new_prompts": True,
            "objscore_threshold": DEFAULT_OBJECT_SCORE_THRESHOLD,
            "hide_info": False,
            "use_webcam": False,                   # -cam
            "disable_save": False,                 # -nosave
            "ffmpeg": None,                        # --ffmpeg
            "crop": False,
            "bg_color_hex": DEFAULT_BG_COLOR_HEX,  # -bg
        }

        # Model
        self.sammodel = None
        self.model_config_dict = None
        self.model_version = None
        self.model_name = None
        self.model_device = None
        self.model_dtype = None
        self.device_config_dict = None
        self._model_key = None

        # Video
        self.vreader = None
        self.vreader_it = None
        self.video_path = None
        self.video_fps = 30.0
        self.total_frames = 0
        self.frame_hw = (1, 1)
        self.frame_idx = 0
        self.is_reversed = False
        self.end_reached = False
        self.is_paused = True
        self._cached_full_frame = None
        self._cached_full_frame_idx = None

        # Image encoding cache (like imgenc_idx_keeper in the script)
        self.encoded_img = None
        self.token_hw = None
        self.preencode_img_hw = None
        self.imgenc_idx = -1
        self.imgenc_config_dict = {}

        # Crop
        self.yx_crop_slice = None
        self.crop_tlbr_norm = None

        # Per-object storage
        self.num_include_buffers = DEFAULT_NUM_OBJECT_BUFFERS
        self.num_obj_buffers = self.num_include_buffers + NUM_EXCLUSION_BUFFERS
        self.objiter = list(range(self.num_obj_buffers))
        self.memory_list = []
        self.prompt_store_log = []  # per-buffer list of 'Store Prompt' events (for undo)
        self.maskresults_list = []
        self.savebuffers_list = []

        # Text prompts (SAM3)
        self.text_prompts_by_object = {}
        self.text_prompt_drafts_by_object = {}
        self.text_candidate_previews = {}
        self.detector_model = None

        # Working prompts (normalized), shared like the original UI overlays
        # (boxes_tlbr_norm_list, fg_xy_norm_list, bg_xy_norm_list)
        self.prompts = ([], [], [])
        self._prompts_consumed_idx = None  # (frame_idx, id of prompt set) bookkeeping

        # UI state
        self.buffer_select_idx = 0
        self.selected_mask_idx = 1
        self.show_preview = False
        self.invert_mask = False
        self.enable_history = True
        self.is_record_enabled = False

        # Masking / compositing
        self.mask_color_bgra = None
        self.save_masking = None
        self.checker = None

        # ffmpeg
        self.use_ffmpeg = False
        self.ffmpeg_path = None

        # Misc
        self.vram_report = PeriodicVRAMReport(update_period_ms=2000)
        self.history = HistoryKeeper()
        self.is_open = False
        self.last_error = None
        self.log = deque(maxlen=60)

    # ------------------------------------------------------------------ logging

    def _log(self, message):
        self.log.append(str(message))
        print(message, flush=True)

    # ------------------------------------------------------------------ config

    def config_snapshot(self):
        return dict(self.cfg)

    def set_config(self, updates: dict):
        """
        Apply a subset of config values. Returns (config, need_reopen) where
        need_reopen is True when the video must be (re)opened for the change
        to take effect (model weights / device / float32 / buffer count).
        """
        with self.lock:
            need_reopen = False
            model_keys = {"model_path", "device", "use_float32", "num_buffers", "disable_save"}
            for key, value in updates.items():
                if key not in self.cfg:
                    continue
                if key == "ffmpeg":
                    value = value if value not in (None, "") else None
                if value == self.cfg.get(key):
                    continue
                if key in model_keys:
                    need_reopen = True
                self.cfg[key] = value

            if "ffmpeg" in updates:
                self._verify_ffmpeg()

            if "bg_color_hex" in updates:
                self._setup_masking()

            if not self.is_open and {"num_buffers", "disable_save"} & updates.keys():
                self._configure_buffers()

            return self.config_snapshot(), need_reopen

    def _configure_buffers(self):
        if self.cfg["disable_save"]:
            self.num_include_buffers = self.num_obj_buffers = 1
        else:
            self.num_include_buffers = self.cfg["num_buffers"]
            self.num_obj_buffers = self.num_include_buffers + NUM_EXCLUSION_BUFFERS
        self.objiter = list(range(self.num_obj_buffers))
        self.buffer_select_idx = min(self.buffer_select_idx, self.num_obj_buffers - 1)

    def _setup_masking(self):
        # Set up masking/chroma-keying for saving frames
        self.mask_color_bgra = FrameCompositing.parse_hex_color(self.cfg["bg_color_hex"])
        self.save_masking = FrameCompositing(self.mask_color_bgra)
        self.checker = CheckerPattern(mask_color_bgra=self.mask_color_bgra)

    def _verify_ffmpeg(self):
        # Note: verify_ffmpeg_path raises SystemExit on bad paths -> catch both
        try:
            self.use_ffmpeg, self.ffmpeg_path = verify_ffmpeg_path(self.cfg["ffmpeg"])
            if self.use_ffmpeg:
                self._log(f"Found valid FFmpeg path: @ {self.ffmpeg_path}")
        except (Exception, SystemExit) as err:  # noqa: BLE001
            self.use_ffmpeg, self.ffmpeg_path = False, None
            self._log(f"Invalid FFmpeg path ({err}). Will save buffers as tarfiles.")

    # ------------------------------------------------------------------ open

    def open(self, video_path=None, use_webcam=None):
        """Load model + open video. Mirrors the script's setup section."""
        with self.lock:
            # Webcam / path
            use_webcam = self.cfg["use_webcam"] if use_webcam is None else bool(use_webcam)
            self.cfg["use_webcam"] = use_webcam
            if use_webcam:
                video_path = 0
            else:
                if video_path in (None, ""):
                    raise ValueError("No video path given (use the Open button)")
                video_path = self._resolve_path(str(video_path))
                if osp.isdir(video_path):
                    raise IsADirectoryError(f"That is a folder, not a video file: {video_path}")
                if not osp.isfile(video_path):
                    raise FileNotFoundError(f"Video file not found: {video_path}")

            # Set up device config
            device_str = self.cfg["device"] or get_default_device_string()
            self.device_config_dict = make_device_config(device_str, self.cfg["use_float32"])

            # Get pathing to model weights (the script hard-codes sam3.pt when unset)
            model_path = self.cfg["model_path"]
            if model_path in (None, "", DEFAULT_MODEL_PATH):
                model_path = DEFAULT_MODEL_FILE
            else:
                model_path = self._resolve_path(str(model_path))
            if not osp.exists(model_path):
                raise FileNotFoundError(f"Model weights not found: {model_path}")

            # Check that we can call ffmpeg if flag was given
            self._verify_ffmpeg()

            # Set up masking/chroma-keying for saving frames (fail early on bad color)
            self._setup_masking()

            # Set up shared image encoder settings
            self.imgenc_config_dict = {
                "max_side_length": self.cfg["base_size_px"],
                "use_square_sizing": not self.cfg["use_aspect_ratio"],
            }

            # Get the model name, for reporting
            self.model_name = osp.basename(str(model_path))

            # Load model weights
            self._log(f"Loading model weights... @ {model_path}")
            self._load_model(model_path)

            # Set up access to video
            self._release_video()
            self.vreader = ReversibleLoopingVideoReader(video_path)
            self.vreader_it = iter(self.vreader)
            self.video_path = video_path
            self.video_fps = self.vreader.get_fps() or 30.0
            sample_frame = self.vreader.get_sample_frame()
            self.total_frames = self.vreader.total_frames
            self.frame_hw = sample_frame.shape[0:2]
            self.frame_idx = 0
            self.is_reversed = False
            self.end_reached = False
            self.is_paused = True
            self.vreader.pause(True)

            # Crop: default to the full frame; the user can draw a crop box
            # (the script shows an interactive crop window when --crop is set)
            self.yx_crop_slice = None
            self.crop_tlbr_norm = None
            if self.cfg["crop"]:
                self._log("Cropping enabled: drag a crop box on the first frame, then click Apply Crop")

            # Initial model run to make sure everything succeeds
            self._log("Encoding image data...")
            sample_for_encode = sample_frame
            if self.cfg["crop"] and self.yx_crop_slice is not None:
                sample_for_encode = sample_frame[self.yx_crop_slice]
            self.encoded_img, self.token_hw, self.preencode_img_hw = self.sammodel.encode_image(
                sample_for_encode, **self.imgenc_config_dict
            )
            self.imgenc_idx = self.frame_idx

            # Run model without prompts as sanity check (gives initial result values)
            prompts = ([], [], [])
            encoded_prompts = self.sammodel.encode_prompts(*prompts)
            init_mask_preds, _ = self.sammodel.generate_masks(
                self.encoded_img, encoded_prompts, blank_promptless_output=False
            )

            # Model reporting (like the script's 'Config' print)
            image_hw_str = f"{self.preencode_img_hw[0]} x {self.preencode_img_hw[1]}"
            token_hw_str = f"{self.token_hw[0]} x {self.token_hw[1]}"
            self._log(
                f"Config ({self.model_name}): Device: {self.model_device} ({self.model_dtype}), "
                f"Resolution HW: {image_hw_str}, Tokens HW: {token_hw_str}"
            )

            # Set up per-object storage for masking/saving results
            self._configure_buffers()
            self.maskresults_list = [MaskResults.create(init_mask_preds) for _ in self.objiter]
            self.savebuffers_list = [SaveBufferData.create() for _ in self.objiter]
            self.memory_list = [
                SAMVideoObjectResults.create(
                    self.cfg["max_memories"], self.cfg["max_pointers"], prompt_history_length=32
                )
                for _ in self.objiter
            ]
            self.prompt_store_log = [[] for _ in self.objiter]

            # Reset prompt/text/UI state
            self.prompts = ([], [], [])
            self.text_prompts_by_object = {}
            self.text_prompt_drafts_by_object = {}
            self.text_candidate_previews = {}
            self.detector_model = None
            self.buffer_select_idx = 0
            self.selected_mask_idx = 1
            self.show_preview = False
            self.invert_mask = False
            self.enable_history = True
            self.is_record_enabled = False
            self._cached_full_frame = None
            self._cached_full_frame_idx = None

            self.is_open = True

            # Store history for use on reload (like the script's HistoryKeeper)
            if use_webcam:
                self.history.store(model_path=model_path)
            else:
                self.history.store(video_path=video_path, model_path=model_path)

            # Read the first frame so the client can render immediately
            self._cache_frame(self._read_current_frame())
            return self.status_dict()

    def _load_model(self, model_path):
        # Reload only when the model-affecting config changed
        key = (str(model_path), self.cfg["device"], self.cfg["use_float32"])
        if self.sammodel is not None and self._model_key == key:
            return
        del self.sammodel
        self.sammodel = None
        self.model_config_dict, self.sammodel = make_sam_from_state_dict(model_path)
        assert self.sammodel.name in ("samv2", "samv3"), (
            "Only SAMv2/v3 models are supported for video predictions!"
        )
        self.sammodel.to(**self.device_config_dict)
        self.model_version = self.sammodel.name
        self.model_device = self.device_config_dict["device"]
        self.model_dtype = str(self.device_config_dict["dtype"]).split(".")[-1]
        self._model_key = key
        self.detector_model = None

    def _release_video(self):
        if self.vreader is not None:
            try:
                self.vreader.release()
            except Exception:  # noqa: BLE001
                pass
            self.vreader = None
            self.vreader_it = None

    def close(self):
        with self.lock:
            self._release_video()
            self.is_open = False
            self._log("Video closed")

    def _resolve_path(self, path):
        path = os.path.expanduser(str(path))
        if not osp.isabs(path):
            cwd_path = osp.abspath(path)
            if osp.exists(cwd_path):
                return cwd_path
            return osp.join(_REPO_ROOT, path)
        return path

    # ------------------------------------------------------------------ frame access
    # (The reader's own iterator is the single source of truth for playback,
    #  exactly like the script's `for is_paused, frame_idx, frame in vreader` loop.)

    def _read_current_frame(self):
        """Read the frame at the reader's current position (paused)."""
        self.vreader.pause(True)
        is_paused, frame_idx, frame = next(self.vreader_it)
        self.frame_idx = frame_idx
        return frame

    def _advance_reader(self):
        """Advance one frame using the reader's forward/reverse/looping logic."""
        if self.total_frames <= 1 and self.is_reversed:
            # Reverse indexing would divide by zero on 1-frame/webcam sources
            self.is_reversed = False
        self.vreader.pause(False)
        is_paused, frame_idx, frame = next(self.vreader_it)
        self.frame_idx = frame_idx
        return frame

    def _cache_frame(self, full_frame):
        self._cached_full_frame = full_frame
        self._cached_full_frame_idx = self.frame_idx
        return full_frame

    def _get_full_frame(self, frame_idx=None):
        """Return the uncropped frame at the given index (seeking if needed)."""
        if frame_idx is not None and int(frame_idx) != self.frame_idx:
            self.vreader.pause(True)
            clamped = max(0, min(int(frame_idx), max(self.total_frames - 1, 0)))
            self.frame_idx = clamped
            self.vreader.set_playback_position(clamped)
            self._cache_frame(self._read_current_frame())
            return self._cached_full_frame
        if self._cached_full_frame_idx == self.frame_idx and self._cached_full_frame is not None:
            return self._cached_full_frame
        self._cache_frame(self._read_current_frame())
        return self._cached_full_frame

    def _crop_frame(self, full_frame):
        if self.cfg["crop"] and self.yx_crop_slice is not None:
            return full_frame[self.yx_crop_slice]
        return full_frame

    def _encode_frame(self, frame_bgr):
        self.encoded_img, self.token_hw, self.preencode_img_hw = self.sammodel.encode_image(
            frame_bgr, **self.imgenc_config_dict
        )
        return self.encoded_img

    def _maybe_encode(self, frame_bgr):
        """Encode 'new' frames as needed (mirrors imgenc_idx_keeper)."""
        if self.imgenc_idx != self.frame_idx:
            self._encode_frame(frame_bgr)
            self.imgenc_idx = self.frame_idx
            return True
        return False

    # ------------------------------------------------------------------ state checks

    def _have_user_prompts(self):
        return self.sammodel.check_have_prompts(*self.prompts)

    def _have_track_prompts(self):
        return any(mem.check_has_prompts() for mem in self.memory_list)

    def _text_preview_active(self):
        preview = self.text_candidate_previews.get(self.buffer_select_idx)
        return preview is not None and preview["frame_idx"] == self.frame_idx

    def _run_display_tracking_step(self, buffer):
        """Display-only tracking step (the script's PAUSED-branch tracker run)."""
        if not self.memory_list[buffer].check_has_prompts():
            return
        selected_memory_dict = self.memory_list[buffer].to_dict()
        obj_score, _, mask_preds, _, _ = self.sammodel.step_video_masking(
            self.encoded_img, **selected_memory_dict
        )
        obj_score = float(obj_score.squeeze().float().cpu().numpy())
        self.maskresults_list[buffer].update(mask_preds, self.selected_mask_idx, obj_score)

    def _discard_stale_text_previews(self):
        # Text candidates are valid only for the frame on which detection ran
        stale = [
            idx for idx, p in self.text_candidate_previews.items() if p["frame_idx"] != self.frame_idx
        ]
        for idx in stale:
            self.text_candidate_previews.pop(idx)
            self.maskresults_list[idx].clear()

    # ------------------------------------------------------------------ PAUSED state

    def _refresh_display(self):
        """
        Recompute the (selected buffer's) displayed mask for the current frame.
        Mirrors the PAUSED branch of the script's main loop:

          - if the user has prompts (or no buffer has tracking prompts) and there
            is no text preview: encode prompts + generate_masks
          - else if the selected buffer has tracking prompts (and no user prompts)
            and the frame is new: run one display-only tracking step
        """
        full_frame = self._get_full_frame()
        frame_bgr = self._crop_frame(full_frame)
        self._discard_stale_text_previews()
        self._maybe_encode(frame_bgr)

        have_user = self._have_user_prompts()
        have_track = self._have_track_prompts()
        has_text = self._text_preview_active()

        paused_mask_preds = None
        paused_obj_score = None

        if (have_user or not have_track) and not has_text:
            encoded_prompts = self.sammodel.encode_prompts(*self.prompts)
            paused_mask_preds, _ = self.sammodel.generate_masks(
                self.encoded_img,
                encoded_prompts,
                mask_hint=None,
                blank_promptless_output=True,
            )

        elif have_track and not have_user and not has_text:
            selected_memory_dict = self.memory_list[self.buffer_select_idx].to_dict()
            paused_obj_score, _, paused_mask_preds, _, _ = self.sammodel.step_video_masking(
                self.encoded_img, **selected_memory_dict
            )
            paused_obj_score = float(paused_obj_score.squeeze().float().cpu().numpy())

        # Store user-interaction results for selected object while paused
        self.maskresults_list[self.buffer_select_idx].update(
            paused_mask_preds, self.selected_mask_idx, paused_obj_score
        )
        return full_frame

    # ------------------------------------------------------------------ prompt API

    def set_prompts(self, boxes=None, fg=None, bg=None):
        """Replace the working prompt set, then recompute (mirrors overlay edits)."""
        with self.lock:
            self._require_open()
            self.prompts = (list(boxes or []), list(fg or []), list(bg or []))
            self._refresh_display()
            return self.display_payload()

    def add_prompt(self, kind, x=None, y=None, x2=None, y2=None):
        """Add a single prompt (client convenience; full-set replacement is preferred)."""
        with self.lock:
            self._require_open()
            if kind == "clear":
                self.prompts = ([], [], [])
            elif kind == "fg_point":
                self.prompts[1].append((float(x), float(y)))
            elif kind == "bg_point":
                self.prompts[2].append((float(x), float(y)))
            elif kind == "box":
                xa, xb = sorted((float(x), float(x2)))
                ya, yb = sorted((float(y), float(y2)))
                self.prompts[0].append(((xa, ya), (xb, yb)))
            else:
                raise ValueError(f"Unknown prompt kind: {kind}")
            self._refresh_display()
            return self.display_payload()

    def select_mask(self, idx):
        """Select one of the 4 mask predictions (like the arrow keys / mask buttons).
        No model run needed - just swap which prediction is shown."""
        with self.lock:
            self._require_open()
            idx = int(idx)
            if idx < 0 or idx > 3:
                raise ValueError(f"Mask index out of range: {idx}")
            self.selected_mask_idx = idx
            self.maskresults_list[self.buffer_select_idx].idx = idx
            return self.display_payload()

    def store_prompt(self, buffer=None):
        """
        'Store Prompt' button: turn the current working prompts (or the selected
        text candidate) into a stored tracking prompt for the selected buffer.
        """
        with self.lock:
            self._require_open()
            buffer = self.buffer_select_idx if buffer is None else int(buffer)
            self._get_full_frame()  # make sure the frame/encoding is current

            selected_text_preview = self.text_candidate_previews.get(buffer)
            has_text_preview = (
                selected_text_preview is not None and selected_text_preview["frame_idx"] == self.frame_idx
            )

            if has_text_preview:
                if self.selected_mask_idx >= selected_text_preview["num_candidates"]:
                    raise ValueError("Select a non-empty text candidate before storing.")
                selected_mask = selected_text_preview["mask_predictions"][0, self.selected_mask_idx]
                init_mem = self.sammodel.initialize_from_mask(self.encoded_img, selected_mask)
                self.memory_list[buffer].store_prompt_result(self.frame_idx, init_mem)
                self._log_stored_prompt(buffer, has_ptr=False)
                if not self.cfg["keep_history_on_new_prompts"]:
                    self.memory_list[buffer].prevframe_buffer.clear()
                self.text_prompts_by_object[buffer] = selected_text_preview["text_prompt"]
                self.text_prompt_drafts_by_object[buffer] = selected_text_preview["text_prompt"]
                self.text_candidate_previews.pop(buffer, None)
                self._log(
                    f"Stored text candidate for Buffer {buffer + 1} "
                    f"({self.memory_list[buffer].get_num_memories()[0]} prompt frame(s) stored)."
                )
            else:
                if not self._have_user_prompts():
                    raise ValueError("No prompts to store: draw a box / points first (or use a text prompt).")
                _, init_mem, init_ptr = self.sammodel.initialize_video_masking(
                    self.encoded_img,
                    *self.prompts,
                    mask_index_select=self.selected_mask_idx,
                )
                self.memory_list[buffer].store_prompt_result(self.frame_idx, init_mem, init_ptr)
                self._log_stored_prompt(buffer, has_ptr=(init_ptr is not None))

            # Clear working prompts after storing (like ui_elems.clear_prompts())
            self.prompts = ([], [], [])

            # Show the tracked result at this frame (the script's next loop
            # iteration runs a display-only tracking step after a prompt is stored)
            if buffer == self.buffer_select_idx:
                self._run_display_tracking_step(buffer)
            return self.display_payload()

    def clear_prompts(self, buffer=None):
        """'Clear Prompts' button: wipe the stored prompt data of the selected buffer."""
        with self.lock:
            self._require_open()
            buffer = self.buffer_select_idx if buffer is None else int(buffer)
            self.memory_list[buffer].prompts_buffer.clear()
            self.prompt_store_log[buffer] = []
            self.maskresults_list[buffer].clear()
            self.text_prompts_by_object.pop(buffer, None)
            self.text_prompt_drafts_by_object.pop(buffer, None)
            self.text_candidate_previews.pop(buffer, None)
            return self.display_payload()

    def _log_stored_prompt(self, buffer, has_ptr):
        """Remember one 'Store Prompt' event so /api/undo_prompt can reverse it.
        Needed because text-candidate stores append no object pointer, which would
        otherwise misalign the prompts_buffer's three deques."""
        log = self.prompt_store_log[buffer]
        log.insert(0, {"has_ptr": has_ptr})
        if len(log) > 32:  # prompts_buffer capacity
            log.pop()

    def undo_prompt(self, buffer=None):
        """'Undo Prompt' button: remove the most recently stored prompt of the
        selected buffer (one 'Store Prompt' step back), keeping older ones."""
        with self.lock:
            self._require_open()
            buffer = self.buffer_select_idx if buffer is None else int(buffer)
            log = self.prompt_store_log[buffer]
            if not log:
                raise ValueError("Nothing to undo: no stored prompts in this buffer.")
            entry = log.pop(0)
            pb = self.memory_list[buffer].prompts_buffer
            pb.idx.popleft()
            pb.memory_history.popleft()
            if entry["has_ptr"] and len(pb.pointer_history) > 0:
                pb.pointer_history.popleft()
            if buffer == self.buffer_select_idx:
                if self.memory_list[buffer].check_has_prompts():
                    self._run_display_tracking_step(buffer)
                else:
                    self.maskresults_list[buffer].clear()
            return self.display_payload()

    def clear_history(self, buffer=None):
        """'Clear History' button: wipe the selected buffer's previous-frame memory."""
        with self.lock:
            self._require_open()
            buffer = self.buffer_select_idx if buffer is None else int(buffer)
            self.memory_list[buffer].prevframe_buffer.clear()
            return self.display_payload()

    def select_buffer(self, idx):
        """Switch the selected buffer (like pressing b/v). Switching buffers
        clears the working prompts, exactly like the script."""
        with self.lock:
            self._require_open()
            idx = int(idx)
            if idx < 0 or idx >= self.num_obj_buffers:
                raise ValueError(f"Buffer index out of range: {idx}")
            if idx != self.buffer_select_idx:
                self.prompts = ([], [], [])
            self.buffer_select_idx = idx
            return self.display_payload()

    # ------------------------------------------------------------------ text prompts (SAM3)

    def _get_detector(self):
        if self.detector_model is None:
            if self.model_version != "samv3":
                raise ValueError("Text prompts require a SAM3 model")
            self.detector_model = self.sammodel.make_detector_model()
        return self.detector_model

    def set_text_prompt(self, text, buffer=None):
        """
        'Set Text Prompt' button (SAM3 only): run text detection on the current
        frame and show up to 4 candidate masks. Mirrors the pending-text handling
        in the script's loop.
        """
        with self.lock:
            self._require_open()
            if self.model_version != "samv3":
                raise ValueError("Text prompts require a SAM3 model")
            buffer = self.buffer_select_idx if buffer is None else int(buffer)
            text = (text or "").strip()
            if not text:
                raise ValueError("Empty text prompt")
            if not self.is_paused:
                raise ValueError("Pause the video before setting a text prompt.")

            full_frame = self._get_full_frame()
            frame = self._crop_frame(full_frame)

            self._log(f"Finding Buffer {buffer + 1} text prompt: {text!r}")
            # The frame may have changed while paused, so do not reuse a
            # potentially stale image encoding from the prior iteration.
            self.encoded_img = self._encode_frame(frame)
            self.imgenc_idx = self.frame_idx

            detector_model = self._get_detector()
            detection_img, _, _ = detector_model.encode_detection_image(frame, **self.imgenc_config_dict)
            encoded_exemplars = detector_model.encode_exemplars(detection_img, text=text)
            detection_masks, _, detection_scores, _ = detector_model.generate_detections(
                detection_img, encoded_exemplars
            )

            # Keep the phrase available for reuse even if no candidates appear
            self.text_prompt_drafts_by_object[buffer] = text

            if detection_masks is None or detection_masks.shape[1] == 0:
                self._log(f"No text candidates were produced for {text!r}.")
                return self.display_payload()

            # Some detection queries can score well while producing an empty mask.
            # Exclude those from the candidate UI.
            all_masks = detection_masks[0]
            all_scores = detection_scores.flatten()
            min_foreground_pixels = max(32, all_masks.shape[-2] * all_masks.shape[-1] // 2000)
            foreground_pixel_counts = (all_masks > 0).flatten(1).sum(dim=1)
            valid_candidate_indices = torch.nonzero(
                foreground_pixel_counts >= min_foreground_pixels, as_tuple=False
            ).flatten()
            if valid_candidate_indices.numel() == 0:
                self._log(
                    f"No non-empty text masks found for {text!r}. "
                    "Try another frame or a different prompt."
                )
                return self.display_payload()

            # Show the best non-empty detections (up to 4); user decides which to store
            num_candidates = min(4, valid_candidate_indices.numel())
            best_scores, best_local_indices = torch.topk(
                all_scores[valid_candidate_indices], k=num_candidates
            )
            best_indices = valid_candidate_indices[best_local_indices]
            candidate_masks = torch.full(
                (1, 4, *detection_masks.shape[-2:]),
                -7,
                dtype=detection_masks.dtype,
                device=detection_masks.device,
            )
            candidate_masks[0, :num_candidates] = detection_masks[0, best_indices]
            candidate_scores = torch.zeros(
                (1, 4), dtype=best_scores.dtype, device=best_scores.device
            )
            candidate_scores[0, :num_candidates] = best_scores

            self.text_candidate_previews[buffer] = {
                "frame_idx": self.frame_idx,
                "text_prompt": text,
                "mask_predictions": candidate_masks,
                "scores": candidate_scores,
                "num_candidates": num_candidates,
            }
            self.maskresults_list[buffer].update(candidate_masks, 0, float(best_scores[0]))
            self.prompts = ([], [], [])
            self.selected_mask_idx = 0
            self.maskresults_list[buffer].idx = 0
            self._log(
                f"Showing {num_candidates} text candidate(s) for Buffer {buffer + 1}. "
                "Select one, then click Store Prompt to save it."
            )
            return self.display_payload()

    def reuse_text_prompt(self, buffer=None):
        """'Reuse Text Prompt' button: re-run this buffer's stored text on the
        current frame (adds another text-derived prompt frame once stored)."""
        with self.lock:
            self._require_open()
            buffer = self.buffer_select_idx if buffer is None else int(buffer)
            saved = self.text_prompt_drafts_by_object.get(
                buffer, self.text_prompts_by_object.get(buffer)
            )
            if not saved:
                raise ValueError(f"Buffer {buffer + 1} has no text prompt to reuse.")
            self._log(f"Reusing Buffer {buffer + 1} text prompt: {saved!r}")
            return self.set_text_prompt(saved, buffer=buffer)

    # ------------------------------------------------------------------ playback

    def seek(self, frame_idx):
        """Move the playback position (like dragging the slider).
        The script wipes displayed masking/prompts on playback adjustments."""
        with self.lock:
            self._require_open()
            if self.total_frames <= 1:
                return self.display_payload()
            # Accept normalized positions (float in [0, 1)) as well as frame indices
            if isinstance(frame_idx, float) and 0.0 <= frame_idx < 1.0:
                frame_idx = int(round(frame_idx * (self.total_frames - 1)))
            frame_idx = max(0, min(int(frame_idx), self.total_frames - 1))

            self.vreader.pause(True)
            self.vreader.set_playback_position(frame_idx)
            self.is_paused = True
            self.end_reached = False
            self._cache_frame(self._read_current_frame())

            # Wipe out masking/contours when jumping around playback
            for maskresult in self.maskresults_list:
                maskresult.clear()
            self.text_candidate_previews.clear()
            self.prompts = ([], [], [])

            # Encode the new frame (the script encodes 'new' frames as needed)
            self._maybe_encode(self._crop_frame(self._cached_full_frame))

            # If the selected buffer has tracking prompts, show its mask at this
            # frame (display-only step, exactly like the script's PAUSED branch)
            if self.memory_list[self.buffer_select_idx].check_has_prompts():
                selected_memory_dict = self.memory_list[self.buffer_select_idx].to_dict()
                obj_score, _, mask_preds, _, _ = self.sammodel.step_video_masking(
                    self.encoded_img, **selected_memory_dict
                )
                obj_score = float(obj_score.squeeze().float().cpu().numpy())
                self.maskresults_list[self.buffer_select_idx].update(
                    mask_preds, self.selected_mask_idx, obj_score
                )
            return self.display_payload()

    def step(self, n=1):
        """Step n frames while paused (like the slider's step buttons)."""
        with self.lock:
            self._require_open()
            if self.total_frames <= 1:
                return self.display_payload()
            target = self.frame_idx + int(n)
            return self.seek(target)

    def set_play(self, playing):
        """Play/Pause (Track) button. Mirrors the SWITCH_PAUSE_OFF / SWITCH_PAUSE_ON
        transition handling in the script."""
        with self.lock:
            self._require_open()
            playing = bool(playing)
            if playing == (not self.is_paused):
                return self.display_payload()

            if playing:
                # SWITCH_PAUSE_OFF: begin tracking
                self.is_paused = False
                self.end_reached = False  # reset here (like the script)
                self.vreader.pause(False)

                # Consume & clear the working prompts
                prompts = self.prompts
                self.prompts = ([], [], [])

                # If a prompt exists when tracking begins, assume we should use it
                if self.sammodel.check_have_prompts(*prompts):
                    _, init_mem, init_ptr = self.sammodel.initialize_video_masking(
                        self.encoded_img,
                        *prompts,
                        mask_index_select=self.maskresults_list[self.buffer_select_idx].idx,
                    )
                    self.memory_list[self.buffer_select_idx].store_prompt_result(
                        self.frame_idx, init_mem, init_ptr
                    )
                    if not self.cfg["keep_history_on_new_prompts"]:
                        self.memory_list[self.buffer_select_idx].prevframe_buffer.clear()

                # If there is no tracking data, clear any on-screen masking
                no_prompt_data = all(mem.check_has_prompts() == 0 for mem in self.memory_list)
                if no_prompt_data:
                    for maskresult in self.maskresults_list:
                        maskresult.clear()
            else:
                # SWITCH_PAUSE_ON: pause
                self.is_paused = True
                self.vreader.pause(True)
                # Consume & clear queued prompts, disable preview (like the script)
                self.prompts = ([], [], [])
                self.show_preview = False
            return self.display_payload()

    def set_reverse(self, reversed_state):
        """'Reverse' toggle: switch forward/reverse playback direction."""
        with self.lock:
            self._require_open()
            self.is_reversed = bool(reversed_state)
            if self.vreader is not None and self.total_frames > 1:
                self.vreader.toggle_reverse_state(self.is_reversed)
            return self.display_payload()

    # ------------------------------------------------------------------ TRACKING state

    def advance_and_track(self):
        """
        Advance one frame and run tracking. Mirrors the TRACKING branch of the
        script's loop plus its recording block and the 'stop at last frame' rule.
        """
        with self.lock:
            self._require_open()

            was_paused = self.is_paused
            full_frame = self._advance_reader()
            self._cache_frame(full_frame)
            frame_bgr = self._crop_frame(full_frame)

            # Stop tracking at last frame (forward direction only)
            if (
                not was_paused
                and not self.is_reversed
                and self.total_frames > 1
                and self.frame_idx >= self.total_frames - 1
            ):
                self.end_reached = True
                self.is_paused = True
                self.vreader.pause(True)
                self._log("Reached end of video. Stopping tracking.")

            # The tracking step for this frame runs if playback was active when
            # the request arrived (even when we just auto-paused at the last
            # frame - matches the script's per-iteration order)
            is_tracking = not was_paused

            self._discard_stale_text_previews()
            self._maybe_encode(frame_bgr)

            if is_tracking:
                discard_on_bad_objscore = not self.cfg["keep_bad_objscores"]
                for objidx in self.objiter:
                    # Don't run objects with no prompts
                    if not self.memory_list[objidx].check_has_prompts():
                        continue
                    obj_score, best_mask_idx, mask_preds, mem_enc, obj_ptr = self.sammodel.step_video_masking(
                        self.encoded_img, **self.memory_list[objidx].to_dict()
                    )
                    obj_score = float(obj_score.squeeze().float().cpu().numpy())
                    tracked_mask_idx = int(best_mask_idx.squeeze().cpu())

                    # Only store history for high-scoring predictions
                    if obj_score < self.cfg["objscore_threshold"] and discard_on_bad_objscore:
                        mask_preds = mask_preds * 0.0
                    elif self.enable_history:
                        self.memory_list[objidx].store_frame_result(self.frame_idx, mem_enc, obj_ptr)

                    self.maskresults_list[objidx].update(mask_preds, tracked_mask_idx, obj_score)

                # Handle recording of segmentation data
                if self.is_record_enabled:
                    self._record_frame(full_frame, frame_bgr)

            return full_frame

    def _record_frame(self, full_frame, frame_bgr):
        """Record masked frames into the per-object save buffers (script logic)."""
        save_hw = frame_bgr.shape[0:2]
        for objidx in self.objiter:
            # Don't save anything for un-tracked objects
            if not self.memory_list[objidx].check_has_prompts():
                continue

            mask_preds, mask_idx = self.maskresults_list[objidx].preds, self.maskresults_list[objidx].idx
            try:
                save_mask_1ch_uint8 = BaseUIControl.create_hires_mask_uint8(
                    mask_preds, mask_idx, save_hw
                )
            except Exception:  # noqa: BLE001
                continue
            if self.invert_mask:
                save_mask_1ch_uint8 = cv2.bitwise_not(save_mask_1ch_uint8)

            # Select whether we use the existing frame/mask or expand to the full (uncropped) sizing
            save_frame = frame_bgr
            if self.cfg["crop"] and self.yx_crop_slice is not None:
                mask_bg = 255 if self.invert_mask else 0
                full_mask_1ch = np.full(full_frame.shape[0:2], mask_bg, dtype=np.uint8)
                full_mask_1ch[self.yx_crop_slice] = save_mask_1ch_uint8
                save_mask_1ch_uint8 = full_mask_1ch
                save_frame = full_frame

            # Mask out image for saving
            save_frame = self.save_masking.mask_frame(save_frame, save_mask_1ch_uint8)

            # Encode frame data in memory (saved in bulk on 'Save Buffer')
            ok_encode, png_encoding = cv2.imencode(".png", save_frame)
            if ok_encode:
                png_bytes = len(png_encoding)
                existing_bytes = self.savebuffers_list[objidx].bytes_per_frame_dict.get(self.frame_idx, 0)
                self.savebuffers_list[objidx].bytes_per_frame_dict[self.frame_idx] = png_bytes
                self.savebuffers_list[objidx].total_bytes += png_bytes - existing_bytes
                self.savebuffers_list[objidx].png_per_frame_dict[self.frame_idx] = png_encoding

    def toggle(self, name):
        """Toggle a UI switch (preview / invert / history / record)."""
        with self.lock:
            self._require_open()
            if name == "preview":
                self.show_preview = not self.show_preview
            elif name == "invert":
                self.invert_mask = not self.invert_mask
            elif name == "history":
                self.enable_history = not self.enable_history
            elif name == "record":
                self.is_record_enabled = not self.is_record_enabled
            else:
                raise ValueError(f"Unknown toggle: {name}")
            return self.display_payload()

    def set_crop(self, tlbr):
        """Apply a crop box (normalized [[x1,y1],[x2,y2]]) - the web version of
        the script's startup crop window (used when --crop is enabled)."""
        with self.lock:
            self._require_open()
            if not self.cfg["crop"]:
                raise ValueError("Cropping is disabled (enable the 'crop' setting first)")
            tlbr = np.asarray(tlbr, dtype=float)
            x1, y1 = tlbr[0]
            x2, y2 = tlbr[1]
            h, w = self.frame_hw
            x1px, y1px = int(round(x1 * w)), int(round(y1 * h))
            x2px, y2px = int(round(x2 * w)), int(round(y2 * h))
            x1px, y1px = max(0, min(x1px, w)), max(0, min(y1px, h))
            x2px, y2px = max(0, min(x2px, w)), max(0, min(y2px, h))
            # Bail if crop is too small (like run_crop_ui)
            if (abs(x2px - x1px) < 5) or (abs(y2px - y1px) < 5):
                x1px, y1px, x2px, y2px = 0, 0, w, h
            self.yx_crop_slice = (slice(y1px, y2px), slice(x1px, x2px))
            self.crop_tlbr_norm = ((x1px / w, y1px / h), (x2px / w, y2px / h))
            self._log(f"Crop applied: x {x1px}-{x2px}, y {y1px}-{y2px}")

            # Re-encode the current frame with the new crop
            self.imgenc_idx = -1
            full_frame = self._get_full_frame()
            self._refresh_display()
            return self.display_payload()

    # ------------------------------------------------------------------ saving

    def save_buffer(self, buffer=None):
        """'Save Buffer' button: save the recorded frames for a buffer
        (ffmpeg mp4 with tarfile fallback - mirrors save_segmentation_results)."""
        with self.lock:
            self._require_open()
            buffer = self.buffer_select_idx if buffer is None else int(buffer)
            png_per_frame_dict = self.savebuffers_list[buffer].png_per_frame_dict
            num_frames = len(png_per_frame_dict)
            if num_frames == 0:
                raise ValueError("No recorded frames to save")

            # Build save pathing
            base_path = self.video_path if not self.cfg["use_webcam"] else "webcam"
            save_folder, save_idx = get_save_name(base_path, "run_video")
            min_fidx, max_fidx = min(png_per_frame_dict.keys()), max(png_per_frame_dict.keys())
            save_name = f"{save_idx}_obj{1 + buffer}_{min_fidx}_to_{max_fidx}_frames"
            save_path_no_ext = osp.join(save_folder, save_name)

            # Save with ffmpeg
            use_ffmpeg = self.use_ffmpeg
            saved_path = None
            if use_ffmpeg:
                self._log("Encoding video...")
                ok_save, saved_path = save_video_stream(
                    self.ffmpeg_path, save_path_no_ext, self.video_fps, png_per_frame_dict,
                    print_progress_indicator=False,
                )
                if ok_save:
                    self._log(f"@ {saved_path}")
                else:
                    self._log("-> Error saving with FFmpeg, will fall back to saving tarfile")
                    use_ffmpeg = False

            # Not using 'else' here, because encoding may have failed
            if not use_ffmpeg:
                self._log(f"Saving frame data ({num_frames} frames)...")
                saved_path = save_video_frames(save_path_no_ext, png_per_frame_dict)
                self._log(f"@ {saved_path}")

            # Trigger clear of data so we don't re-save it
            self.savebuffers_list[buffer].clear()
            self.use_ffmpeg = use_ffmpeg
            return {"ok": True, "path": saved_path}

    def clear_buffer(self, buffer=None):
        """'Clear Buffer' button: wipe the recorded (in-memory) frames for a buffer."""
        with self.lock:
            self._require_open()
            buffer = self.buffer_select_idx if buffer is None else int(buffer)
            self.savebuffers_list[buffer].clear()
            return {"ok": True}

    def save_state(self):
        """
        The 'Save' button. Mirrors the end-of-script block:
        save <repo_root>/tracking_states/<video_stem>.pt (webcam: webcam.pt)
        with the tracking state of all buffers that have prompts
        (plus their text prompts).
        """
        with self.lock:
            self._require_open()
            has_any_prompts = any(mem.check_has_prompts() for mem in self.memory_list)
            if not has_any_prompts:
                self._log("No prompts stored - nothing to save")
                return {
                    "ok": True, "saved": False, "path": None, "objects": [],
                    "message": "No prompts stored - nothing saved",
                }

            # Only save objects that actually have prompts
            save_data = {}
            for objidx in self.objiter:
                if self.memory_list[objidx].check_has_prompts():
                    save_data[objidx] = self.memory_list[objidx]

            saved_text_prompts = {
                objidx: self.text_prompts_by_object[objidx]
                for objidx in save_data
                if objidx in self.text_prompts_by_object
            }
            # Save to <repo_root>/tracking_states/, named after the video
            # (clip.mp4 -> tracking_states/clip.pt); webcam -> webcam.pt.
            os.makedirs(STATE_SAVE_DIR, exist_ok=True)
            if self.video_path and osp.isfile(self.video_path):
                stem = osp.splitext(osp.basename(self.video_path))[0]
            else:
                stem = "webcam"
            save_path = osp.join(STATE_SAVE_DIR, f"{stem}.pt")
            exclusions = [idx for idx in save_data if idx >= self.num_include_buffers]
            tracking_state = make_tracking_state(save_data, saved_text_prompts, exclusion_buffers=exclusions)
            torch.save(tracking_state, save_path)
            self._log(f"Saved tracking state to {osp.abspath(save_path)}")
            return {"ok": True, "saved": True, "path": save_path, "objects": sorted(save_data.keys())}

    # ------------------------------------------------------------------ rendering

    def _hires_mask_uint8(self, mask_preds, mask_idx, output_hw):
        """Binary hi-res mask (script helper BaseUIControl.create_hires_mask_uint8)."""
        return BaseUIControl.create_hires_mask_uint8(mask_preds, mask_idx, output_hw)

    def _render_display_image(self, full_frame):
        """
        Composite the display image (frame + selected mask outlines / checker
        preview + other objects' outlines), mirroring update_main_display_image
        plus the unselected-objects polygon overlay.
        """
        buffer = self.buffer_select_idx
        frame_bgr = self._crop_frame(full_frame)
        frame_h, frame_w = frame_bgr.shape[0:2]
        mr = self.maskresults_list[buffer]

        try:
            mask_uint8 = self._hires_mask_uint8(mr.preds, mr.idx, (frame_h, frame_w))
        except Exception:  # noqa: BLE001
            mask_uint8 = np.zeros((frame_h, frame_w), dtype=np.uint8)
        # Invert for display if needed
        disp_mask_uint8 = cv2.bitwise_not(mask_uint8) if self.invert_mask else mask_uint8

        if self.show_preview:
            # Checker background to suggest alpha (no contours, like the script)
            disp = self.checker.superimpose(frame_bgr, disp_mask_uint8)
            return disp

        disp = frame_bgr.copy()

        # Selected object: semi-transparent green overlay over the mask region
        if (disp_mask_uint8 > 0).any():
            overlay = disp.copy()
            overlay[disp_mask_uint8 > 0] = (0, 255, 0)  # BGR: pure green (R,G,B = 0,255,0)
            disp = cv2.addWeighted(overlay, 0.35, disp, 0.65, 0)

        # Unselected objects' outlines (dim, like the unselected overlay)
        for other in self.objiter:
            if other == buffer:
                continue
            other_mr = self.maskresults_list[other]
            try:
                other_mask = self._hires_mask_uint8(other_mr.preds, other_mr.idx, (frame_h, frame_w))
            except Exception:  # noqa: BLE001
                continue
            have_o, contours_o = get_contours_from_mask(other_mask, normalize=True)
            if have_o:
                contours_o_px = pixelize_contours(tuple(contours_o), disp.shape)
                for c in contours_o_px:
                    cv2.polylines(disp, [np.asarray(c, dtype=np.int32)], isClosed=True,
                                  color=(140, 110, 50), thickness=1)

        return disp

    def _render_previews(self):
        """Render the 4 mask preview thumbnails (script: update_mask_preview_buttons)."""
        buffer = self.buffer_select_idx
        preds = self.maskresults_list[buffer].preds  # Bx4xHxW
        try:
            preds_uint8 = ((preds.squeeze(0) > 0.0) * 255).byte().cpu().numpy()  # 4xHxW
        except Exception:  # noqa: BLE001
            preds_uint8 = np.zeros((4, 1, 1), dtype=np.uint8)
        if self.invert_mask:
            preds_uint8 = np.bitwise_not(preds_uint8)
        target = 320  # longest side of each preview; aspect ratio preserved
        return [b64_png_gray(preds_uint8[i], max_side_length=target) for i in range(4)]

    def display_payload(self):
        """Build the JSON payload for a display update (image + previews + state).
        Call with the session lock held."""
        full_frame = self._get_full_frame()
        disp = self._render_display_image(full_frame)
        disp = scale_to_max_side(disp, int(self.cfg["display_size"]))
        buffer = self.buffer_select_idx
        preview = self.text_candidate_previews.get(buffer)
        text_preview = None
        if preview is not None and preview["frame_idx"] == self.frame_idx:
            scores = [round(float(s), 3) for s in preview["scores"][0].tolist()]
            text_preview = {
                "text_prompt": preview["text_prompt"],
                "num_candidates": preview["num_candidates"],
                "scores": scores,
            }
        return {
            "frame_b64": b64_jpeg(disp),
            "previews_b64": self._render_previews(),
            "frame_idx": self.frame_idx,
            "total_frames": self.total_frames,
            "fps": self.video_fps,
            "is_paused": self.is_paused,
            "is_reversed": self.is_reversed,
            "end_reached": self.end_reached,
            "buffer": buffer,
            "mask_idx": self.selected_mask_idx,
            "score": round(self.maskresults_list[buffer].objscore, 3) if self.maskresults_list else 0.0,
            "num_buffers": self.num_obj_buffers,
            "num_include_buffers": self.num_include_buffers,
            "num_prompt_mems": self.memory_list[buffer].get_num_memories()[0] if self.memory_list else 0,
            "prompts": {
                "boxes": [list(b) for b in self.prompts[0]],
                "fg": [list(p) for p in self.prompts[1]],
                "bg": [list(p) for p in self.prompts[2]],
            },
            "text_preview": text_preview,
            "text_draft": self.text_prompt_drafts_by_object.get(buffer),
            "text_stored": self.text_prompts_by_object.get(buffer),
            "use_webcam": self.cfg["use_webcam"],
            "log": list(self.log)[-12:],
        }

    def display(self, advance=False):
        """
        Full display request. If advance=True and playback is active, step the
        video (tracking) first; otherwise render the current state.
        """
        with self.lock:
            self._require_open()
            if advance and not self.is_paused:
                self.advance_and_track()
            return self.display_payload()

    # ------------------------------------------------------------------ status

    def status_dict(self):
        with self.lock:
            buffer = min(self.buffer_select_idx, max(self.num_obj_buffers - 1, 0))
            num_prompt_mems = num_prev_mems = 0
            score = 0.0
            if buffer < len(self.memory_list):
                num_prompt_mems, num_prev_mems = self.memory_list[buffer].get_num_memories()
            if buffer < len(self.maskresults_list):
                score = round(self.maskresults_list[buffer].objscore, 3)
            vram = self.vram_report.get_vram_usage()
            buffer_info = []
            for i in self.objiter:
                mem = self.memory_list[i] if i < len(self.memory_list) else None
                sb = self.savebuffers_list[i] if i < len(self.savebuffers_list) else None
                mp, pp = mem.get_num_memories() if mem is not None else (0, 0)
                buffer_info.append({
                    "idx": i,
                    "has_prompts": bool(mem.check_has_prompts()) if mem is not None else False,
                    "num_prompt_mems": mp,
                    "num_prev_mems": pp,
                    "mb": round(sb.total_bytes / 1_000_000, 2) if sb is not None else 0.0,
                    "text_prompt": self.text_prompts_by_object.get(i),
                    "text_draft": self.text_prompt_drafts_by_object.get(i),
                })
            token_hw_str = f"{self.token_hw[0]} x {self.token_hw[1]}" if self.token_hw else "-"
            return {
                "open": self.is_open,
                "warning": self.last_error,
                "model": {
                    "name": self.model_name,
                    "version": self.model_version,
                    "device": self.model_device,
                    "dtype": self.model_dtype,
                    "tokens": token_hw_str,
                },
                "video": {
                    "path": None if self.cfg["use_webcam"] else self.video_path,
                    "use_webcam": self.cfg["use_webcam"],
                    "fps": self.video_fps,
                    "total_frames": self.total_frames,
                    "frame_idx": self.frame_idx,
                    "hw": list(self.frame_hw) if self.frame_hw else None,
                },
                "ui": {
                    "buffer": self.buffer_select_idx,
                    "mask_idx": self.selected_mask_idx,
                    "is_paused": self.is_paused,
                    "is_reversed": self.is_reversed,
                    "show_preview": self.show_preview,
                    "invert_mask": self.invert_mask,
                    "enable_history": self.enable_history,
                    "is_record_enabled": self.is_record_enabled,
                    "num_buffers": self.num_obj_buffers,
                    "num_include_buffers": self.num_include_buffers,
                },
                "score": score,
                "num_prompt_mems": num_prompt_mems,
                "num_prev_mems": num_prev_mems,
                "vram_mb": vram,
                "buffers": buffer_info,
                "config": self.config_snapshot(),
                "has_text_preview": self._text_preview_active(),
                "text_draft": self.text_prompt_drafts_by_object.get(buffer),
                "text_stored": self.text_prompts_by_object.get(buffer),
                "crop": {
                    "enabled": self.cfg["crop"],
                    "tlbr_norm": self.crop_tlbr_norm,
                },
                "use_ffmpeg": self.use_ffmpeg,
                "log": list(self.log)[-12:],
            }

    def _require_open(self):
        if not self.is_open or self.sammodel is None or self.vreader is None:
            raise RuntimeError("No video is open. Use the Open button first.")


# Global session (single-user tool; all access serialized with the session lock)
SESSION = Session()


# ---------------------------------------------------------------------------------------------------------------------
# %% Video Segmentation task queue (Task 2)
#
# Background queue that runs `load_prompts_run_video.py`-equivalent segmentation
# jobs. Each queued job segments ONE video using a saved tracking-state (.pt)
# file. A "folder" submission expands into one job per .mp4 (exactly like
# load_prompts_run_dir.py, which shells out to load_prompts_run_video.py per clip).
#
# A single worker thread drains the queue so jobs run one at a time (queued),
# and each job reports live per-frame progress. The model is loaded once and
# cached per (model_path, device, float32) so a whole folder reuses one model.


DEFAULT_SEG_MODEL_PATH = None
DEFAULT_SEG_DEVICE = get_default_device_string()
DEFAULT_SEG_BASE_SIZE = DEFAULT_BASE_SIZE
DEFAULT_SEG_NUM_BUFFERS = DEFAULT_NUM_OBJECT_BUFFERS
DEFAULT_SEG_BG_COLOR_HEX = DEFAULT_BG_COLOR_HEX
DEFAULT_SEG_PURE_TEXT_SCORE_THRESHOLD = 0.5


def _seg_default_config():
    """Default segmentation config (mirrors load_prompts_run_video.py defaults)."""
    return {
        "model_path": DEFAULT_MODEL_FILE,   # -m (script hard-codes sam3.pt when unset)
        "device": DEFAULT_SEG_DEVICE,        # -d
        "use_float32": False,                # -f32
        "use_aspect_ratio": True,            # -ar
        "base_size_px": DEFAULT_SEG_BASE_SIZE,   # -b
        "num_buffers": DEFAULT_SEG_NUM_BUFFERS,  # -n
        "bg_color_hex": DEFAULT_SEG_BG_COLOR_HEX,  # -bg
        "ffmpeg": None,                      # --ffmpeg
        "pure_text": False,                  # --pure_text
        "pure_text_score_threshold": DEFAULT_SEG_PURE_TEXT_SCORE_THRESHOLD,
    }


def _normalize_seg_config(cfg: dict) -> dict:
    """Fill in any missing segmentation config keys with defaults, then coerce types."""
    base = _seg_default_config()
    for key, value in base.items():
        if key not in cfg or cfg[key] in (None, ""):
            cfg[key] = value
    # Coerce numeric / bool fields
    cfg["use_float32"] = bool(cfg.get("use_float32"))
    cfg["use_aspect_ratio"] = bool(cfg.get("use_aspect_ratio"))
    cfg["pure_text"] = bool(cfg.get("pure_text"))
    try:
        cfg["base_size_px"] = int(cfg.get("base_size_px") or DEFAULT_SEG_BASE_SIZE)
    except (TypeError, ValueError):
        cfg["base_size_px"] = DEFAULT_SEG_BASE_SIZE
    try:
        cfg["num_buffers"] = max(1, int(cfg.get("num_buffers") or DEFAULT_SEG_NUM_BUFFERS))
    except (TypeError, ValueError):
        cfg["num_buffers"] = DEFAULT_SEG_NUM_BUFFERS
    try:
        cfg["pure_text_score_threshold"] = float(
            cfg.get("pure_text_score_threshold") or DEFAULT_SEG_PURE_TEXT_SCORE_THRESHOLD
        )
    except (TypeError, ValueError):
        cfg["pure_text_score_threshold"] = DEFAULT_SEG_PURE_TEXT_SCORE_THRESHOLD
    cfg["model_path"] = str(cfg.get("model_path") or DEFAULT_MODEL_FILE)
    cfg["device"] = str(cfg.get("device") or DEFAULT_SEG_DEVICE)
    cfg["bg_color_hex"] = str(cfg.get("bg_color_hex") or DEFAULT_SEG_BG_COLOR_HEX)
    cfg["ffmpeg"] = (str(cfg["ffmpeg"]) if cfg.get("ffmpeg") else None)
    return cfg


class RepairCancelled(Exception):
    """Internal signal used to stop repair I/O before a job is deleted."""


class SegJob:
    """One queued video-segmentation job (a single input video + prompt file)."""

    def __init__(self, job_id, kind, prompt_path, video_path, config,
                 batch_id=None, batch_label=None, prompt_paths=None):
        self.job_id = job_id
        self.kind = kind                      # "video"
        self.prompt_path = prompt_path        # first .pt file (as given)
        # All .pt files for this job (merged into one exemplar bank when >1)
        self.prompt_paths = (
            [str(p) for p in prompt_paths] if prompt_paths
            else ([str(prompt_path)] if prompt_path else [])
        )
        self.video_path = video_path          # input video (as given / resolved)
        self.config = config                  # normalized dict
        self.batch_id = batch_id              # groups a folder's jobs (None for singles)
        self.batch_label = batch_label        # folder name for folder batches
        self.label = osp.basename(video_path)
        # runtime state (mutated by the worker)
        self.status = "queued"                # queued | running | done | error | cancelled
        self.phase = "waiting"                # waiting | loading | running | saving
        self.current_frame = 0
        self.total_frames = 0
        self.message = ""
        self.error = None
        self.saved_paths = []
        self.exclusion_buffers = set()
        self.created_at = time.time()
        self.started_at = None
        self.finished_at = None
        self._cancel_requested = False
        # 追加要求1: wall clock of the first processed frame (ETA rate base;
        # excludes model/prompt loading time)
        self.frames_started_at = None
        # 追加要求2: mask preview / accept / delete state (finished jobs only)
        self.preview_status = "none"     # none | queued | generating | ready | error
        self.preview_progress = 0.0      # 0..1 while generating
        self.preview_error = None
        # Accepted repair PNG overrides exist that are newer than preview_mp4.
        self.preview_needs_regen = False
        self.accepted = False
        self.artifact_id = uuid4().hex
        self._preview_dir_override = None
        self.repair_storage_key = self.artifact_id
        # Frame repair state (finished jobs only): re-track a flawed frame
        # range seeded from an adjacent frame's mask. Repaired frames are
        # staged (under .repair_staging/<job_id>/) and encoded into a
        # separate preview mp4; the original files are only rewritten on
        # accept.
        self.repair_status = "none"     # none | running | ready | error | accepting
        self.repair_progress = 0.0      # 0..1 while repairing / applying
        self.repair_error = None
        # each repair clip: {frames, direction, seed_frame, status}
        # status: pending | accepted | discarded (decided clips are kept so
        # the row can still show which frames were repaired)
        self.repair_clips = []
        self.repair_active_clip = None  # clip index while one is being applied
        self.repair_phase = None        # human-readable stage while accepting
        # Serializes preview/repair writes and deletion for this job.
        self._repair_io_lock = threading.Lock()

    def request_cancel(self):
        self._cancel_requested = True

    def cancel_requested(self):
        return self._cancel_requested

    # ------------------------------------------------------------- result paths
    def mask_name(self):
        """Results folder name for this job (video file name without extension)."""
        return osp.splitext(osp.basename(self.video_path))[0]

    def preview_dir(self):
        if self._preview_dir_override is not None:
            return self._preview_dir_override
        video_name = self.mask_name()
        suffix = f"_{self.artifact_id}"
        # Leave room for the task ID when the source name is near NAME_MAX.
        max_name_bytes = 255 - len(os.fsencode(suffix))
        while len(os.fsencode(video_name)) > max_name_bytes:
            video_name = video_name[:-1]
        return osp.join(MASK_PNG_ROOT, ".jobs", video_name + suffix)

    def preview_png_dir(self):
        """Where Preview generates the rgba mask frames (before Accept)."""
        return osp.join(self.preview_dir(), "frames")

    def preview_mp4_path(self):
        """White-background mask preview video written by Preview."""
        return osp.join(self.preview_dir(), "preview.mp4")

    def accept_dest_dir(self):
        """Where Accept moves the frames: ./videos/<garment>/<mask_name>/."""
        garment_name = "_".join(self.mask_name().split("_")[:-1])
        return osp.join(VIDEOS_DEST_ROOT, garment_name, self.mask_name())

    def repair_staging_dir(self):
        """Staging area for a pending frame repair (per-object + merged frames)."""
        return osp.join(MASK_PNG_ROOT, ".repair_staging", self.repair_storage_key)

    def repair_clip_mp4_path(self, clip_index):
        """Preview video for one pending repair clip (originals untouched)."""
        return osp.join(self.preview_dir(), f"repair-{clip_index}.mp4")

    def repair_mp4_paths(self):
        """All leftover repair-clip preview videos for this job."""
        folder = self.preview_dir()
        if not osp.isdir(folder):
            return []
        return [
            osp.join(folder, n)
            for n in os.listdir(folder)
            if n.startswith("repair-") and n.endswith(".mp4")
        ]

    def repair_overrides_dir(self):
        """Accepted repaired preview frames, kept so that a later Preview
        regeneration (which re-extracts the result tars, possibly stale
        because a repair skipped the tar rewrite) re-applies the repairs."""
        return osp.join(MASK_PNG_ROOT, ".repair_overrides", self.repair_storage_key)

    def _repair_load_meta(self):
        """Fill repair_clips from the staging metadata (e.g. after a server
        restart, when the in-memory state is lost)."""
        if self.repair_clips:
            return
        meta_path = osp.join(self.repair_staging_dir(), "meta.json")
        if not osp.isfile(meta_path):
            return
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            raw_clips = meta.get("clips")
            if raw_clips is None:
                # old single-clip meta written before multi-clip repair
                raw_clips = [{
                    "frames": meta.get("frames", []),
                    "direction": meta.get("direction") or "forward",
                    "seed_frame": meta.get("seed_frame"),
                    "status": "pending",
                }]
            self.repair_clips = [
                {
                    "index": int(c.get("index", i)),
                    "frames": [int(f) for f in c.get("frames", [])],
                    "direction": str(c.get("direction") or "forward"),
                    "seed_frame": c.get("seed_frame"),
                    "status": str(c.get("status") or "pending"),
                }
                for i, c in enumerate(raw_clips)
                if c.get("frames")
            ]
        except Exception:  # noqa: BLE001
            pass

    def tar_result_paths(self):
        """This job's saved tarfile results (the inputs for Preview/Delete)."""
        return [p for p in self.saved_paths if str(p).endswith(".tar")]

    def num_object_buffers(self):
        return max(int(self.config["num_buffers"]), max(self.exclusion_buffers, default=-1) + 1)

    def result_masking(self):
        color = FrameCompositing.parse_hex_color(self.config["bg_color_hex"])
        if self.exclusion_buffers:
            # The channel is used as a binary mask by previews and seed masks.
            color = (*color[:3], 0)
        return FrameCompositing(color)

    def to_dict(self):
        elapsed = None
        if self.started_at is not None:
            end = self.finished_at if self.finished_at is not None else time.time()
            elapsed = round(end - self.started_at, 1)
        progress = (self.current_frame / self.total_frames) if self.total_frames > 0 else 0.0
        # 追加要求1: estimated remaining time while frames are being processed
        eta_seconds = None
        if (
            self.status == "running"
            and self.total_frames > 0
            and 0 < self.current_frame < self.total_frames
            and self.frames_started_at is not None
        ):
            frame_elapsed = time.time() - self.frames_started_at
            if frame_elapsed >= 1.0:
                rate = self.current_frame / frame_elapsed
                if rate > 0:
                    eta_seconds = round(
                        (self.total_frames - self.current_frame) / rate, 1
                    )
        # 追加要求2: preview / accept state (derived from disk for finished jobs)
        has_tars = False
        accepted = False
        preview_status = self.preview_status
        preview_url = None
        repair_status = self.repair_status
        repair_clips = []
        if self.status == "done":
            has_tars = any(osp.isfile(p) for p in self.tar_result_paths())
            accepted = self.accepted and osp.isdir(self.accept_dest_dir())
            # "queued" and "generating" are live worker states: keep them as
            # is. Otherwise derive the state from what exists on disk.
            if preview_status not in ("generating", "queued"):
                if preview_status != "error" and osp.isfile(self.preview_mp4_path()):
                    preview_status = "ready"
                    preview_url = f"/api/seg/preview_video?job_id={self.job_id}"
                elif preview_status != "error":
                    preview_status = "none"
            # Same for frame repairs: a staging meta with pending clips
            # means a ready repair, e.g. after a server restart.
            if repair_status not in ("running", "accepting", "error"):
                self._repair_load_meta()
                if any(c["status"] == "pending" for c in self.repair_clips):
                    repair_status = "ready"
            for clip in self.repair_clips:
                s = clip["frames"][0]
                e = clip["frames"][-1]
                entry = {
                    "index": clip["index"],
                    "frames": list(clip["frames"]),
                    "range": [s, e],
                    "direction": clip["direction"],
                    "status": clip["status"],
                    "clip": None,
                    "url": None,
                }
                if clip["status"] == "pending" and self.total_frames > 0:
                    clip_start = max(0, s - REPAIR_CLIP_PAD)
                    clip_end = min(e + REPAIR_CLIP_PAD, self.total_frames - 1)
                    entry["clip"] = [clip_start, clip_end]
                    if osp.isfile(self.repair_clip_mp4_path(clip["index"])):
                        entry["url"] = (
                            f"/api/seg/repair_video?job_id={self.job_id}"
                            f"&clip={clip['index']}"
                        )
                repair_clips.append(entry)
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "batch_id": self.batch_id,
            "batch_label": self.batch_label,
            "label": self.label,
            "prompt_path": self.prompt_path,
            "prompt_paths": list(self.prompt_paths),
            "video_path": self.video_path,
            "status": self.status,
            "phase": self.phase,
            "current_frame": self.current_frame,
            "total_frames": self.total_frames,
            "progress": progress,
            "message": self.message,
            "error": self.error,
            "saved_paths": list(self.saved_paths),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed": elapsed,
            "eta_seconds": eta_seconds,
            "has_tars": has_tars,
            "accepted": accepted,
            "preview_status": preview_status,
            "preview_progress": round(self.preview_progress, 3),
            "preview_error": self.preview_error,
            "preview_needs_regen": self.preview_needs_regen,
            "preview_url": preview_url,
            "repair_status": repair_status,
            "repair_progress": round(self.repair_progress, 3),
            "repair_phase": self.repair_phase,
            "repair_error": self.repair_error,
            "repair_clips": repair_clips,
            "repair_active_clip": self.repair_active_clip,
        }

    def to_storage(self):
        """Serializable fields used to persist finished jobs across restarts."""
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "batch_id": self.batch_id,
            "batch_label": self.batch_label,
            "prompt_path": self.prompt_path,
            "prompt_paths": list(self.prompt_paths),
            "video_path": self.video_path,
            "config": dict(self.config),
            "exclusion_buffers": sorted(self.exclusion_buffers),
            "status": self.status,
            "phase": self.phase,
            "current_frame": self.current_frame,
            "total_frames": self.total_frames,
            "message": self.message,
            "error": self.error,
            "saved_paths": list(self.saved_paths),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "preview_needs_regen": self.preview_needs_regen,
            "artifact_id": self.artifact_id,
            "repair_storage_key": self.repair_storage_key,
            "accepted": self.accepted,
        }


class SegmentationQueue:
    """Thread-safe FIFO queue + single worker running segmentation jobs."""

    def __init__(self):
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._jobs = []           # all jobs, submission order
        self._by_id = {}
        self._pending = deque()   # queued job_ids in FIFO order
        self._worker = None
        self._counter = 0
        # 追加要求1: finished-job persistence (survives restarts)
        self._history_loaded = False
        # 追加要求2: at most one mask preview generates at a time; further
        # requests wait in this FIFO queue (their bars show a 0% progress
        # ring until their turn starts)
        self._preview_queue = deque()
        self._preview_worker_thread = None
        self._preview_active_job = None
        # cached model (model access is serialized with _model_lock: the
        # segmentation worker and a frame repair may both use it)
        self._model = None
        self._model_key = None
        self._model_name = None
        self._model_lock = threading.Lock()

    # ------------------------------------------------------------- lifecycle
    def start(self):
        with self._lock:
            self._load_history()
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._worker_loop, name="seg-queue-worker", daemon=True
                )
                self._worker.start()
            if self._preview_worker_thread is None:
                self._preview_worker_thread = threading.Thread(
                    target=self._preview_worker_loop,
                    name="seg-preview-worker", daemon=True,
                )
                self._preview_worker_thread.start()

    # ------------------------------------------------------------- persistence
    def _load_history(self):
        """Restore finished jobs from disk. They are shown in the queue but
        never re-run (追加要求1: the finished list survives restarts)."""
        if self._history_loaded:
            return
        self._history_loaded = True
        if not osp.isfile(JOB_HISTORY_FILE):
            return
        try:
            with open(JOB_HISTORY_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            entries = data.get("jobs", []) if isinstance(data, dict) else data
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return
        restored = []
        legacy_acceptance = []
        for d in entries:
            if not isinstance(d, dict) or not d.get("job_id"):
                continue
            try:
                job = SegJob(
                    job_id=str(d["job_id"]),
                    kind=str(d.get("kind", "video")),
                    prompt_path=str(d.get("prompt_path", "")),
                    video_path=str(d.get("video_path", "")),
                    config=_normalize_seg_config(dict(d.get("config") or {})),
                    batch_id=d.get("batch_id"),
                    batch_label=d.get("batch_label"),
                    prompt_paths=d.get("prompt_paths"),
                )
            except Exception:  # noqa: BLE001
                continue
            job.status = str(d.get("status", "cancelled"))
            job.phase = str(d.get("phase", "idle"))
            job.current_frame = int(d.get("current_frame", 0) or 0)
            job.total_frames = int(d.get("total_frames", 0) or 0)
            job.message = str(d.get("message", "") or "")
            job.error = d.get("error")
            job.saved_paths = list(d.get("saved_paths") or [])
            job.exclusion_buffers = set(d.get("exclusion_buffers") or [])
            job.created_at = float(d.get("created_at") or time.time())
            job.started_at = d.get("started_at")
            job.finished_at = d.get("finished_at")
            job.preview_needs_regen = bool(d.get("preview_needs_regen", False))
            artifact_id = d.get("artifact_id")
            if not artifact_id:
                # Legacy MP4s were shared by basename, so rebuild from the job's
                # own tars. Its repair PNGs already lived in a per-job directory.
                identity = json.dumps([job.job_id, job.video_path, d.get("created_at")])
                artifact_id = uuid5(NAMESPACE_URL, identity).hex
            job.artifact_id = artifact_id
            job.repair_storage_key = d.get("repair_storage_key", job.job_id)
            job.accepted = bool(d.get("accepted", False))
            if job.status in ("queued", "running"):
                # the server went away while the job was still active
                job.status = "cancelled"
                job.phase = "idle"
                job.message = "Server restarted before this job finished"
                job.finished_at = time.time()
            if job.status not in ("done", "error", "cancelled"):
                continue
            if job.status == "done":
                previous_dir = osp.join(MASK_PNG_ROOT, ".jobs", job.artifact_id)
                preview_dir = job.preview_dir()
                if osp.isdir(previous_dir) and not osp.lexists(preview_dir):
                    try:
                        os.rename(previous_dir, preview_dir)
                    except OSError as err:
                        if osp.isdir(previous_dir) and not osp.isdir(preview_dir):
                            job._preview_dir_override = previous_dir
                            print(f"Could not rename preview directory for {job.job_id}: {err}")
            restored.append(job)
            if job.status == "done" and "accepted" not in d:
                legacy_acceptance.append(job)
        if not restored:
            return
        destinations = Counter(job.accept_dest_dir() for job in restored if job.status == "done")
        for job in legacy_acceptance:
            dest = job.accept_dest_dir()
            job.accepted = destinations[dest] == 1 and osp.isdir(dest)
        restored.sort(key=lambda j: (j.created_at, j.job_id))
        with self._lock:
            self._jobs = restored + self._jobs
            for j in restored:
                self._by_id.setdefault(j.job_id, j)
            # never reuse an id that a persisted job already owns
            for j in self._jobs:
                for jid in (j.job_id, j.batch_id or ""):
                    digits = "".join(ch for ch in str(jid) if ch.isdigit())
                    if digits:
                        self._counter = max(self._counter, int(digits))
            print(f"Restored {len(restored)} finished segmentation job(s) "
                  f"from {JOB_HISTORY_FILE}")

    def _persist_finished(self):
        """Write all finished jobs to disk. Must be called holding self._lock."""
        entries = [
            j.to_storage()
            for j in self._jobs
            if j.status in ("done", "error", "cancelled")
        ]
        try:
            tmp = JOB_HISTORY_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"version": 1, "jobs": entries}, fh, indent=1)
            os.replace(tmp, JOB_HISTORY_FILE)
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    # ------------------------------------------------------------- helpers
    def _next_id(self, prefix):
        self._counter += 1
        return f"{prefix}{self._counter}"

    @staticmethod
    def _resolve_path(path):
        path = os.path.expanduser(str(path))
        if not osp.isabs(path):
            cwd_path = osp.abspath(path)
            if osp.exists(cwd_path):
                return cwd_path
            return osp.join(_REPO_ROOT, path)
        return path

    def _get_model(self, model_path, device_str, use_float32):
        key = (str(model_path), str(device_str), bool(use_float32))
        if self._model is not None and self._model_key == key:
            return self._model, self._model_name
        # (re)load
        if self._model is not None:
            del self._model
            self._model = None
        device_config_dict = make_device_config(device_str, use_float32)
        model_config_dict, model = make_sam_from_state_dict(model_path)
        assert model.name in ("samv2", "samv3"), "Only SAMv2/v3 models are supported!"
        model.to(**device_config_dict)
        self._model = model
        self._model_key = key
        self._model_name = model.name
        return model, model.name

    # ------------------------------------------------------------- submission
    def submit(self, kind, prompt_path=None, video_path=None, input_dir=None,
               config=None, prompt_paths=None, video_paths=None):
        """Queue a segmentation task. kind: 'video' or 'dir'. Returns created jobs.

        ``prompt_paths`` may list several .pt files (all describing the same
        object(s)); they are merged into one exemplar bank before running.
        ``video_paths`` may list several specific video files; each becomes
        its own job (several are grouped as one batch).
        """
        if isinstance(prompt_paths, str):
            prompt_paths = [prompt_paths]
        raw_paths = list(prompt_paths) if prompt_paths else ([prompt_path] if prompt_path else [])
        raw_paths = [str(p).strip() for p in raw_paths if p and str(p).strip()]
        if not raw_paths:
            raise ValueError("A prompt (.pt) file path is required")
        resolved_paths = []
        for raw in raw_paths:
            rp = self._resolve_path(raw)
            if not osp.isfile(rp):
                raise FileNotFoundError(f"Prompt file not found: {rp}")
            if rp not in resolved_paths:
                resolved_paths.append(rp)
        prompt_path = resolved_paths[0]

        cfg = _normalize_seg_config(dict(config) if config else {})

        with self._lock:
            batch_id = None
            created = []
            if kind == "video":
                if isinstance(video_paths, str):
                    video_paths = [video_paths]
                raw_videos = (
                    list(video_paths) if video_paths else ([video_path] if video_path else [])
                )
                raw_videos = [str(v).strip() for v in raw_videos if v and str(v).strip()]
                if not raw_videos:
                    raise ValueError("A video file path is required for a specific-videos task")
                resolved_videos = []
                for raw in raw_videos:
                    vpath = self._resolve_path(raw)
                    if osp.isdir(vpath):
                        raise IsADirectoryError(f"That is a folder, not a video file: {vpath}")
                    if not osp.isfile(vpath):
                        raise FileNotFoundError(f"Video file not found: {vpath}")
                    if vpath not in resolved_videos:
                        resolved_videos.append(vpath)
                if len(resolved_videos) == 1:
                    job = SegJob(
                        job_id=self._next_id("j"), kind="video", prompt_path=prompt_path,
                        video_path=resolved_videos[0], config=cfg,
                        prompt_paths=resolved_paths,
                    )
                    self._register(job)
                    created.append(job)
                else:
                    batch_id = self._next_id("b")
                    batch_label = f"selected videos ({len(resolved_videos)})"
                    for vpath in resolved_videos:
                        job = SegJob(
                            job_id=self._next_id("j"), kind="video", prompt_path=prompt_path,
                            video_path=vpath, config=cfg,
                            batch_id=batch_id, batch_label=batch_label,
                            prompt_paths=resolved_paths,
                        )
                        self._register(job)
                        created.append(job)
            elif kind == "dir":
                if not input_dir or not str(input_dir).strip():
                    raise ValueError("A videos folder path is required for a folder task")
                dpath = self._resolve_path(str(input_dir))
                if not osp.isdir(dpath):
                    raise NotADirectoryError(f"Not a directory: {dpath}")
                video_names = sorted(
                    n for n in os.listdir(dpath)
                    if n.lower().endswith(".mp4") and osp.isfile(osp.join(dpath, n))
                )
                if not video_names:
                    raise ValueError(f"No .mp4 videos found in {dpath}")
                batch_id = self._next_id("b")
                batch_label = osp.basename(osp.normpath(dpath)) or dpath
                for name in video_names:
                    job = SegJob(
                        job_id=self._next_id("j"), kind="video", prompt_path=prompt_path,
                        video_path=osp.join(dpath, name), config=cfg,
                        batch_id=batch_id, batch_label=batch_label,
                        prompt_paths=resolved_paths,
                    )
                    self._register(job)
                    created.append(job)
            else:
                raise ValueError(f"Unknown task kind: {kind!r}")
            self._cond.notify_all()

        return [j.to_dict() for j in created]

    def _register(self, job):
        self._jobs.append(job)
        self._by_id[job.job_id] = job
        self._pending.append(job.job_id)
        # Keep the UI list bounded: trim oldest finished jobs beyond a cap.
        self._trim_locked()

    def _trim_locked(self):
        cap = 200
        finished = [j for j in self._jobs if j.status in ("done", "error", "cancelled")]
        if len(finished) > cap:
            # remove oldest finished (front of list) beyond the cap
            to_remove = set()
            seen = 0
            for j in self._jobs:
                if j.status in ("done", "error", "cancelled"):
                    seen += 1
                    if seen > cap:
                        to_remove.add(j.job_id)
            if to_remove:
                self._jobs = [j for j in self._jobs if j.job_id not in to_remove]
                for jid in to_remove:
                    self._by_id.pop(jid, None)
                    while self._pending and self._pending[0] == jid:
                        self._pending.popleft()
                self._persist_finished()

    # ------------------------------------------------------------- queries
    def status(self):
        with self._lock:
            jobs = [j.to_dict() for j in self._jobs]
            counts = {"queued": 0, "running": 0, "done": 0, "error": 0, "cancelled": 0}
            for j in self._jobs:
                counts[j.status] = counts.get(j.status, 0) + 1
        return {"jobs": jobs, "counts": counts, "is_busy": counts["running"] > 0}

    def cancel(self, job_id):
        with self._lock:
            job = self._by_id.get(job_id)
            if job is None:
                raise ValueError(f"No such job: {job_id}")
            if job.status == "queued":
                job.status = "cancelled"
                job.finished_at = time.time()
                job.message = "Cancelled (was queued)"
                # drop from pending if still there
                try:
                    self._pending.remove(job_id)
                except ValueError:
                    pass
                self._persist_finished()
            elif job.status == "running":
                job.request_cancel()
                job.message = "Cancellation requested (finishing current frame)"
            else:
                raise ValueError(f"Job is {job.status}; cannot cancel")
            self._cond.notify_all()
        return job.to_dict()

    def clear_all(self):
        """'Clear all' (formerly 'Clear finished'): remove every finished
        job bar (and from the persisted history) AND wipe all generated
        segmentation artifacts - the Python equivalent of clear_all.sh.
        Source .mp4 videos under ./videos/ are never removed. Queued and
        running jobs are left in the queue (a running job may fail if its
        results are deleted while it is saving)."""
        with self._lock:
            before = len(self._jobs)
            self._jobs = [j for j in self._jobs if j.status in ("queued", "running")]
            self._by_id = {j.job_id: j for j in self._jobs}
            self._pending = deque(j.job_id for j in self._jobs if j.status == "queued")
            removed_jobs = before - len(self._jobs)
            # 追加要求1: user actively cleared -> drop from disk too
            self._persist_finished()
        # Disk cleanup outside the lock: rmtree on large frame trees can be
        # slow and must not block queue progress updates.
        removed_paths = self._clear_disk_artifacts()
        return {"removed_jobs": removed_jobs, "removed_paths": removed_paths}

    def _clear_disk_artifacts(self):
        """Python equivalent of clear_all.sh. Returns the removed paths.

        - for each ./videos/<group>/<name>.mp4, remove ./videos/<group>/<name>/
          (the source .mp4 file itself is kept)
        - clear the contents of ./saved_images/run_video/
        - clear the contents of ./generated_mask_videos/
        """
        removed = []
        if osp.isdir(VIDEOS_DEST_ROOT):
            with os.scandir(VIDEOS_DEST_ROOT) as group_it:
                for group in group_it:
                    if not group.is_dir():
                        continue
                    with os.scandir(group.path) as entry_it:
                        for entry in entry_it:
                            if entry.is_file() and entry.name.endswith(".mp4"):
                                frame_dir = entry.path[: -len(".mp4")]
                                if osp.isdir(frame_dir):
                                    shutil.rmtree(frame_dir, ignore_errors=True)
                                    removed.append(frame_dir)
        removed.extend(self._clear_dir_contents(SAVED_FRAMES_DIR))
        removed.extend(self._clear_dir_contents(MASK_PNG_ROOT))
        return removed

    @staticmethod
    def _clear_dir_contents(dir_path):
        """Remove every top-level entry of dir_path (contents only, like
        clear_all.sh). Missing directories are skipped."""
        removed = []
        if not osp.isdir(dir_path):
            return removed
        with os.scandir(dir_path) as entry_it:
            for entry in entry_it:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        shutil.rmtree(entry.path, ignore_errors=True)
                    else:
                        os.remove(entry.path)
                    removed.append(entry.path)
                except OSError:
                    pass
        return removed

    def delete_job(self, job_id):
        """Remove a cancelled job's bar from the list (and from the persisted
        history, so it does not come back after a restart). Cancelled jobs
        have no saved results, so there is nothing else to delete."""
        with self._lock:
            job = self._by_id.get(job_id)
            if job is None:
                raise ValueError(f"No such job: {job_id}")
            if job.status != "cancelled":
                raise ValueError(
                    f"Only cancelled jobs can be deleted this way (job is {job.status})"
                )
            self._jobs = [j for j in self._jobs if j.job_id != job_id]
            self._by_id.pop(job_id, None)
            try:
                self._pending.remove(job_id)
            except ValueError:
                pass
            # 追加要求1: user actively removed it -> drop from disk too
            self._persist_finished()
            self._cond.notify_all()
        return job.to_dict()

    # ------------------------------------------------------------- mask preview / accept / delete
    # 追加要求2: mirrors check_generated_masks.py, but keeps the generated
    # rgba frames in each job's preview directory until Accept moves
    # them to ./videos/<garment>/<mask_name>/.

    def get_job(self, job_id):
        with self._lock:
            return self._by_id.get(job_id)

    def start_preview(self, job_id):
        """Queue the job for background mask-preview generation.

        At most one preview generates at a time. If another preview is
        already generating, this job simply waits in the FIFO queue (its bar
        shows a 0% ring) and starts automatically when its turn comes.
        Returns (job_dict, queued) where queued is True when the job has to
        wait behind another preview."""
        with self._lock:
            job = self._by_id.get(job_id)
            if job is None:
                raise ValueError(f"No such job: {job_id}")
            if job.status != "done":
                raise ValueError(
                    f"Only finished jobs support mask preview (job is {job.status})"
                )
            if job.preview_status in ("queued", "generating"):
                raise ValueError(
                    "Preview is already queued or generating for this job"
                )
            tars = [p for p in job.tar_result_paths() if osp.isfile(p)]
            if not tars:
                raise ValueError(
                    "No tar result files for this job "
                    "(results were saved as mp4 or already deleted)"
                )
            # This job starts immediately only if nothing is generating and
            # nothing is already waiting ahead of it in the queue.
            queued = (
                self._preview_active_job is not None
                or len(self._preview_queue) > 0
            )
            self._enqueue_preview_locked(job)
        return job.to_dict(), queued

    def _enqueue_preview_locked(self, job):
        """Add a finished job to the preview FIFO queue (state resets to a
        0% "queued" ring). Must be called holding self._lock."""
        job.preview_status = "queued"
        job.preview_progress = 0.0
        job.preview_error = None
        self._preview_queue.append(job.job_id)
        self._cond.notify_all()

    def _set_preview_progress(self, job, value):
        with self._lock:
            if job.status == "done" and job.preview_status == "generating":
                job.preview_progress = max(0.0, min(1.0, float(value)))

    def _preview_worker_loop(self):
        """Generate mask previews strictly one at a time, in FIFO order.
        Queued jobs sit at a 0% ring until this loop reaches them."""
        while True:
            with self._cond:
                while not self._preview_queue:
                    self._cond.wait()
                job_id = self._preview_queue.popleft()
                job = self._by_id.get(job_id)
                if (
                    job is None
                    or job.status != "done"
                    or job.preview_status != "queued"
                ):
                    # job was removed (Clear all / Delete) while waiting
                    continue
                job.preview_status = "generating"
                job.preview_progress = 0.0
                self._preview_active_job = job.job_id
            try:
                with job._repair_io_lock:
                    if job.cancel_requested():
                        continue
                    self._generate_preview(job)
                    with self._lock:
                        if job.preview_status == "generating":
                            job.preview_status = "ready"
                            job.preview_progress = 1.0
                            job.preview_needs_regen = False
                            self._persist_finished()
            except RepairCancelled:
                continue
            except Exception as err:  # noqa: BLE001
                with self._lock:
                    if job.preview_status == "generating":
                        job.preview_status = "error"
                        job.preview_error = f"{type(err).__name__}: {err}"
                traceback.print_exc()
            finally:
                with self._lock:
                    if self._preview_active_job == job.job_id:
                        self._preview_active_job = None

    @staticmethod
    def _compose_preview_frame(layers, exclusions):
        """Composite included BGRA layers, then clear pixels in any exclusion."""
        first = layers[0][1]
        if any(img is None or img.ndim != 3 or img.shape[2] != 4 for _, img in layers):
            raise ValueError("Expected a BGRA mask image for every preview layer")
        if any(img.shape != first.shape for _, img in layers):
            raise ValueError("Preview layers have different dimensions")
        included = [img for idx, img in layers if idx not in exclusions]
        frame = included[0].copy() if included else np.zeros_like(first)
        for img in included[1:]:
            mask = img[..., 3] > 0
            frame[mask] = img[mask]
        for idx, img in layers:
            if idx in exclusions:
                frame[img[..., 3] > 0] = 0
        return frame

    def _generate_preview(self, job):
        """Build the preview in a fresh workspace and publish it after encoding."""
        result_paths = job.tar_result_paths()
        for path in result_paths:
            if self._tar_obj_index(path) in job.exclusion_buffers and not osp.isfile(path):
                raise ValueError(f"Missing Exclude buffer result: {osp.basename(path)}")
        tars = sorted((p for p in result_paths if osp.isfile(p)), key=osp.basename)
        preview_dir = job.preview_dir()
        os.makedirs(preview_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="build-", dir=preview_dir, ignore_cleanup_errors=True) as tmp_root:
            staged_frames = osp.join(tmp_root, "frames")
            os.mkdir(staged_frames)
            # 1) extract every tar into its own folder (progress 0.00 -> 0.08)
            layers = []
            for i, tar_path in enumerate(tars):
                obj_idx = self._tar_obj_index(tar_path)
                if job.exclusion_buffers and obj_idx is None:
                    raise ValueError(f"Cannot identify the buffer for result tar: {osp.basename(tar_path)}")
                extract_path = osp.join(tmp_root, str(i))
                os.makedirs(extract_path, exist_ok=True)
                with tarfile.open(tar_path, "r") as tar:
                    tar.extractall(path=extract_path, filter="data")
                pngs = {
                    name: osp.join(extract_path, name) for name in os.listdir(extract_path)
                    if name.lower().endswith(".png") and not name.startswith(".")
                }
                layers.append((obj_idx, pngs))
                self._set_preview_progress(job, 0.08 * (i + 1) / len(tars))

            if not layers:
                raise ValueError("No result tars for Mask Preview")
            includes = [frames for idx, frames in layers if idx not in job.exclusion_buffers]
            if includes and any(frames.keys() != includes[0].keys() for frames in includes[1:]):
                raise ValueError("Included object results contain different frame indices")
            names = sorted(includes[0] if includes else {name for _, frames in layers for name in frames})
            if not names:
                raise ValueError("No png frames found inside the tar file(s)")

            if len(layers) == 1 and includes:
                for name, path in includes[0].items():
                    os.replace(path, osp.join(staged_frames, name))
                self._set_preview_progress(job, 0.55)
            else:
                done = {"n": 0}
                done_lock = threading.Lock()

                def merge_frame(name):
                    frame_layers = [
                        (idx, cv2.imread(frames[name], cv2.IMREAD_UNCHANGED))
                        for idx, frames in layers if name in frames
                    ]
                    frame = self._compose_preview_frame(frame_layers, job.exclusion_buffers)
                    if not cv2.imwrite(osp.join(staged_frames, name), frame):
                        raise ValueError(f"Failed to write mask frame {name}")
                    with done_lock:
                        done["n"] += 1
                        self._set_preview_progress(
                            job, 0.08 + 0.47 * done["n"] / len(names)
                        )

                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(merge_frame, names))

            # Accepted repairs replace matching frames without adding frames.
            frame_paths = [osp.join(staged_frames, name) for name in names]
            overrides_dir = job.repair_overrides_dir()
            if osp.isdir(overrides_dir):
                for name, path in zip(names, frame_paths):
                    repaired = osp.join(overrides_dir, name)
                    if osp.isfile(repaired):
                        shutil.copyfile(repaired, path)

            staged_video = osp.join(tmp_root, "preview.mp4")
            self._encode_preview_video(job, frame_paths, staged_video, cancel_check=job.cancel_requested)
            self._rebuild_pending_repair_previews(job, tmp_root)
            if job.cancel_requested():
                raise RepairCancelled("Preview was cancelled for deletion")
            png_dir = job.preview_png_dir()
            previous_frames = osp.join(tmp_root, "previous_frames")
            if osp.lexists(png_dir):
                os.replace(png_dir, previous_frames)
            try:
                os.replace(staged_frames, png_dir)
                os.replace(staged_video, job.preview_mp4_path())
            except OSError:
                if not osp.exists(staged_frames):
                    os.replace(png_dir, staged_frames)
                if osp.lexists(previous_frames):
                    os.replace(previous_frames, png_dir)
                raise

    def _rebuild_pending_repair_previews(self, job, tmp_root):
        """Recover missing repair videos from this job's staged frames."""
        job._repair_load_meta()
        for clip in job.repair_clips:
            output = job.repair_clip_mp4_path(clip["index"])
            if clip["status"] != "pending" or osp.isfile(output):
                continue
            merged = osp.join(self._repair_clip_dir(job, clip["index"]), "merged")
            paths = [osp.join(merged, f"{idx:08d}.png") for idx in clip["frames"]]
            if not paths or not all(osp.isfile(path) for path in paths):
                continue
            staged = osp.join(tmp_root, osp.basename(output))
            self._encode_preview_video(job, paths, staged, progress=lambda _: None, cancel_check=job.cancel_requested)
            os.replace(staged, output)

    def _encode_preview_video(
        self, job, frame_paths, out_path, progress=None, cancel_check=None
    ):
        """Encode a preview MP4 with parallel frame preparation.

        This follows check_generated_masks.py's ordered ``pool.map`` design:
        PNG reads/compositing are parallel, while one writer appends frames in
        source order. A bounded future queue avoids retaining an entire long
        video's decoded frames in memory.
        """
        try:
            import imageio  # lazy: only needed while generating a preview
        except ImportError as err:
            raise RuntimeError(
                "imageio / imageio-ffmpeg is required to encode the mask preview mp4"
            ) from err
        writer = imageio.get_writer(
            out_path, fps=30, codec="libx264", quality=5,
            ffmpeg_params=["-movflags", "+faststart"],
        )

        def prepare_frame(path):
            if cancel_check is not None and cancel_check():
                raise RepairCancelled("Repair was cancelled for deletion")
            data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if data is None or data.ndim < 3 or data.shape[2] < 4:
                raise ValueError(f"Failed to read mask frame: {path}")
            frame = data[:, :, :3].copy()
            frame[data[:, :, 3] == 0] = 255  # white outside the masked region
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        try:
            n = len(frame_paths)
            path_it = iter(frame_paths)
            pending = deque()
            with ThreadPoolExecutor(max_workers=PREVIEW_IO_WORKERS) as pool:
                # Submit only a small window ahead of the writer.  Unlike a
                # plain Executor.map on a long 4K video, this caps decoded
                # frame memory while preserving strictly ordered output.
                for _ in range(min(PREVIEW_IO_PREFETCH, n)):
                    try:
                        pending.append(pool.submit(prepare_frame, next(path_it)))
                    except StopIteration:
                        break
                for i in range(n):
                    if cancel_check is not None and cancel_check():
                        raise RepairCancelled("Repair was cancelled for deletion")
                    frame = pending.popleft().result()
                    try:
                        pending.append(pool.submit(prepare_frame, next(path_it)))
                    except StopIteration:
                        pass
                    writer.append_data(frame)
                    if progress is not None:
                        progress((i + 1) / n)
                    else:
                        self._set_preview_progress(job, 0.55 + 0.45 * (i + 1) / n)
        finally:
            writer.close()

    def accept_job(self, job_id):
        """Move the generated rgba frames to ./videos/<garment>/<mask_name>/.
        Re-accepting the same job is a no-op."""
        with self._lock:
            job = self._by_id.get(job_id)
            if job is None:
                raise ValueError(f"No such job: {job_id}")
            if job.status != "done":
                raise ValueError(f"Only finished jobs can be accepted (job is {job.status})")
            png_dir = job.preview_png_dir()
            dest = job.accept_dest_dir()
            if job.accepted and osp.isdir(dest):
                return job.to_dict()
            if job.preview_status in ("queued", "generating") or job.repair_status in ("running", "accepting"):
                raise ValueError("Wait for preview generation or repair to finish before accepting")
            has_pngs = osp.isdir(png_dir) and any(
                n.lower().endswith(".png") for n in os.listdir(png_dir)
            )
            if not has_pngs:
                raise ValueError(
                    "No generated mask frames to accept - press Preview first "
                    "(the preview frames were already moved to ./videos/ or deleted)"
                )
            if osp.exists(dest):
                raise ValueError(f"Destination already exists: {dest}")
            os.makedirs(osp.dirname(dest), exist_ok=True)
            shutil.move(png_dir, dest)
            job.accepted = True
            job.message = f"Accepted: mask frames moved to {dest}"
            self._persist_finished()
        return job.to_dict()

    def delete_artifacts(self, job_id):
        """Delete a finished job's artifacts and remove its task entry.

        Frames already accepted under ./videos/ are kept. Removing the entry
        here (rather than leaving an empty finished job behind) also removes
        it from the persisted server-restart history.
        """
        # Cancel preview/repair writes and wait without holding the queue lock.
        with self._lock:
            job = self._by_id.get(job_id)
            if job is None:
                raise ValueError(f"No such job: {job_id}")
            if job.status != "done":
                raise ValueError(f"Only finished jobs can be deleted (job is {job.status})")
            job.request_cancel()
        with job._repair_io_lock:
            with self._lock:
                job = self._by_id.get(job_id)
                if job is None:
                    raise ValueError(f"No such job: {job_id}")
                removed = []
                # drop a queued preview so the worker does not start it after
                # the tars are gone
                try:
                    self._preview_queue.remove(job_id)
                except ValueError:
                    pass
                for path in list(job.saved_paths):
                    if osp.isfile(path):
                        os.remove(path)
                        removed.append(path)
                    tmp_path = path + ".repair.tmp"
                    if osp.isfile(tmp_path):
                        os.remove(tmp_path)
                        removed.append(tmp_path)
                preview_dir = job.preview_dir()
                if osp.isdir(preview_dir):
                    shutil.rmtree(preview_dir)
                    removed.append(preview_dir)
                repair_staging = job.repair_staging_dir()
                if osp.isdir(repair_staging):
                    shutil.rmtree(repair_staging, ignore_errors=True)
                    removed.append(repair_staging)
                overrides_dir = job.repair_overrides_dir()
                if osp.isdir(overrides_dir):
                    shutil.rmtree(overrides_dir, ignore_errors=True)
                    removed.append(overrides_dir)
                self._jobs = [j for j in self._jobs if j.job_id != job_id]
                self._by_id.pop(job_id, None)
                self._persist_finished()
        return {"ok": True, "removed": removed, "deleted_job_id": job_id}

    # ------------------------------------------------------------- frame repair
    # Repair for isolated flawed frames: seed a fresh tracking run from the
    # previous or next frame's saved mask (initialize_from_mask), then
    # re-track the requested frame range with step_video_masking. The repaired
    # frames are staged (originals are never touched) and encoded into a
    # separate repair preview mp4; the user then either accepts (rewriting the
    # result tars + preview frames) or discards (staging deleted, originals
    # kept as-is).

    @staticmethod
    def _parse_repair_frames(raw):
        """Parse a user frame spec ('123', '130-132', '123,130-132') into a
        sorted, de-duplicated list of ints."""
        if raw is None:
            return []
        if isinstance(raw, (list, tuple)):
            tokens = [str(x) for x in raw]
        else:
            tokens = [t for t in str(raw).replace("，", ",").split(",") if t.strip()]
        frames = set()
        for token in tokens:
            token = token.strip()
            if not token:
                continue
            try:
                if "-" in token:
                    start_s, _, end_s = token.partition("-")
                    start, end = int(start_s), int(end_s)
                    if start < 0 or end < start:
                        raise ValueError
                    frames.update(range(start, end + 1))
                else:
                    value = int(token)
                    if value < 0:
                        raise ValueError
                    frames.add(value)
            except ValueError:
                raise ValueError(
                    f"Invalid frame spec: {token!r} (use e.g. 123 or 130-132)"
                )
        return sorted(frames)

    def _set_repair_progress(self, job, value):
        with self._lock:
            if job.status == "done" and job.repair_status in ("running", "accepting"):
                job.repair_progress = max(0.0, min(1.0, float(value)))

    def _set_repair_phase(self, job, phase):
        with self._lock:
            if job.status == "done" and job.repair_status in ("running", "accepting"):
                job.repair_phase = phase

    @staticmethod
    def _tar_obj_index(tar_path):
        """Object buffer index from a tar name written by _save_results
        ('..._obj{1+objidx}_..._to_..._frames.tar'), or None if unparseable."""
        match = re.search(r"obj(\d+)_", osp.basename(tar_path))
        if not match:
            return None
        idx = int(match.group(1)) - 1
        return idx if idx >= 0 else None

    def _map_tar_to_objects(self, job, obj_idxs):
        """Map each object buffer to its result tar (parsed from the tar name;
        falls back to the single-tar / single-object case)."""
        tars = [p for p in job.tar_result_paths() if osp.isfile(p)]
        tar_by_obj = {}
        for tar_path in tars:
            idx = self._tar_obj_index(tar_path)
            if idx is not None:
                tar_by_obj[idx] = tar_path
        if len(tars) == 1 and len(obj_idxs) == 1:
            tar_by_obj.setdefault(obj_idxs[0], tars[0])
        missing = [i for i in obj_idxs if i not in tar_by_obj]
        if missing:
            raise ValueError(
                "Cannot map tar results to object buffer(s) "
                f"{[i + 1 for i in missing]}"
            )
        return tar_by_obj

    @staticmethod
    def _read_video_frame(video_path, frame_idx):
        """One full-resolution frame (orientation auto-corrected, same as the
        playback reader). None when the frame can't be read."""
        vcap = create_VideoCapture(video_path)
        try:
            vcap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = vcap.read()
            return frame if ok else None
        finally:
            vcap.release()

    @staticmethod
    def _read_seed_mask_from_tar(tar_path, frame_idx):
        """Mask (alpha > 0) of a saved rgba frame inside a result tar; None
        when the frame is missing or has no alpha channel."""
        name = f"{frame_idx:08d}.png"
        try:
            with tarfile.open(tar_path, "r") as tar:
                try:
                    member = tar.getmember(name)
                except KeyError:
                    return None
                fh = tar.extractfile(member)
                raw = fh.read() if fh is not None else None
        except (tarfile.TarError, OSError):
            return None
        if not raw:
            return None
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim < 3 or img.shape[2] < 4:
            return None
        return img[..., 3] > 0

    @staticmethod
    def _rewrite_tar_repaired_frames(
        tar_path, obj_staging_dir, frames, progress=None, cancel_check=None
    ):
        """Rebuild a result tar, replacing the given frame indices with the
        repaired pngs from obj_staging_dir (all other members copy through).
        The tar can be many GB, so report per-member copy progress when a
        callback is given (it is called with a fraction 0..1)."""
        replacements = {}
        for frame_idx in frames:
            src = osp.join(obj_staging_dir, f"{frame_idx:08d}.png")
            if osp.isfile(src):
                with open(src, "rb") as fh:
                    replacements[f"{frame_idx:08d}.png"] = fh.read()
        if not replacements:
            return
        tmp_path = tar_path + ".repair.tmp"
        with tarfile.open(tar_path, "r") as src_tar, \
                tarfile.open(tmp_path, "w") as dst_tar:
            members = src_tar.getmembers()
            total = len(members) or 1
            for i, member in enumerate(members):
                if cancel_check is not None and cancel_check():
                    raise RepairCancelled("Repair was cancelled for deletion")
                if member.name in replacements:
                    data = replacements[member.name]
                    new_info = tarfile.TarInfo(name=member.name)
                    new_info.size = len(data)
                    new_info.mtime = member.mtime
                    new_info.mode = member.mode
                    dst_tar.addfile(new_info, io.BytesIO(data))
                elif member.isfile():
                    src_fh = src_tar.extractfile(member)
                    if src_fh is not None:
                        dst_tar.addfile(member, src_fh)
                    else:
                        dst_tar.addfile(member)
                else:
                    dst_tar.addfile(member)
                if progress is not None:
                    progress((i + 1) / total)
        os.replace(tmp_path, tar_path)

    @staticmethod
    def _parse_repair_clips(raw_clips, total):
        """Parse the requested repair clips into validated clip dicts.

        Each raw clip is {frames, direction}; frames are a contiguous range
        (e.g. '130-135' or 130 for a single frame) and direction is
        'forward' (seed = frame before the range) or 'backward' (seed =
        frame after the range). Clips must not overlap. The result is
        sorted by start frame with stable indices."""
        if raw_clips is None:
            return []
        if isinstance(raw_clips, dict):
            raw_clips = [raw_clips]
        clips = []
        for raw in raw_clips:
            direction = str(raw.get("direction") or "forward")
            if direction not in ("forward", "backward"):
                raise ValueError("Clip direction must be 'forward' or 'backward'")
            frames = SegmentationQueue._parse_repair_frames(raw.get("frames"))
            if not frames:
                raise ValueError("Each clip needs a frame range (e.g. 130-135)")
            if frames != list(range(frames[0], frames[-1] + 1)):
                raise ValueError(
                    f"Each clip must be a contiguous range, got frames {frames}"
                )
            if any(f < 0 or f >= total for f in frames):
                raise ValueError(f"Frame index out of range 0..{total - 1}: {frames}")
            seed = (frames[0] - 1) if direction == "forward" else (frames[-1] + 1)
            if not (0 <= seed < total):
                side = "before" if direction == "forward" else "after"
                raise ValueError(
                    f"Need a saved mask {side} clip {frames[0]}-{frames[-1]} as "
                    f"the tracking seed (seed frame {seed} is out of range "
                    f"0..{total - 1})"
                )
            clips.append({
                "index": 0,
                "frames": frames,
                "direction": direction,
                "seed_frame": seed,
                "status": "pending",
            })
        if not clips:
            raise ValueError("No clips to repair (set A/B points on the preview bar)")
        clips.sort(key=lambda c: c["frames"][0])
        for prev, cur in zip(clips, clips[1:]):
            if cur["frames"][0] <= prev["frames"][-1]:
                raise ValueError(
                    f"Clips {prev['frames'][0]}-{prev['frames'][-1]} and "
                    f"{cur['frames'][0]}-{cur['frames'][-1]} overlap - "
                    "adjust the ranges"
                )
        for i, clip in enumerate(clips):
            clip["index"] = i
        return clips

    def start_repair(self, job_id, clips_raw):
        """Validate + launch a background multi-clip frame repair.
        Returns the job dict."""
        with self._lock:
            job = self._by_id.get(job_id)
            if job is None:
                raise ValueError(f"No such job: {job_id}")
            if job.status != "done":
                raise ValueError("Only finished jobs support frame repair")
            if bool(job.config.get("pure_text")):
                raise ValueError(
                    "Frame repair needs a tracking-mode job (pure_text jobs "
                    "generate independent per-frame detections)"
                )
            if job.accepted and osp.isdir(job.accept_dest_dir()):
                raise ValueError(
                    "Mask frames are already accepted - frame repair is not available"
                )
            if job.repair_status == "running":
                raise ValueError("A frame repair is already running for this job")
            if job.repair_status == "accepting":
                raise ValueError("A repair is being applied - wait for it to finish")
            total = int(job.total_frames or 0)
            if total <= 0:
                raise ValueError("This job has no recorded frame count - cannot repair")
            clips = self._parse_repair_clips(clips_raw, total)
            if not [p for p in job.tar_result_paths() if osp.isfile(p)]:
                raise ValueError(
                    "No tar result files for this job (results deleted or saved as mp4)"
                )
            png_dir = job.preview_png_dir()
            if not (
                osp.isdir(png_dir)
                and any(n.lower().endswith(".png") for n in os.listdir(png_dir))
            ):
                raise ValueError(
                    "Press Preview first: the repair preview is built on top of "
                    "the generated mask frames"
                )
            # drop leftovers of an earlier (stale / failed) pending repair
            staging = job.repair_staging_dir()
            if osp.isdir(staging):
                shutil.rmtree(staging, ignore_errors=True)
            for mp4 in job.repair_mp4_paths():
                try:
                    os.remove(mp4)
                except OSError:  # noqa: BLE001
                    pass
            job.repair_status = "running"
            job.repair_progress = 0.0
            job.repair_error = None
            job.repair_phase = None
            job.repair_active_clip = None
            job.repair_clips = clips
        threading.Thread(
            target=self._run_repair, args=(job, clips),
            name=f"seg-repair-{job.job_id}", daemon=True,
        ).start()
        return job.to_dict()

    def _run_repair(self, job, clips):
        """Worker thread wrapper: record ready / error on the job."""
        try:
            with job._repair_io_lock:
                if job.cancel_requested():
                    raise RepairCancelled("Repair was cancelled for deletion")
                self._execute_repair(job, clips)
            with self._lock:
                if job.repair_status == "running":
                    job.repair_status = "ready"
                    job.repair_progress = 1.0
        except RepairCancelled:
            # Delete holds off cleanup until this worker releases its I/O lock.
            return
        except Exception as err:  # noqa: BLE001
            with self._lock:
                if job.repair_status == "running":
                    job.repair_status = "error"
                    job.repair_error = f"{type(err).__name__}: {err}"
            traceback.print_exc()

    def _execute_repair(self, job, clips):
        """Re-track each clip from its seed frame's saved mask and build the
        staged repaired frames + one short preview mp4 per clip. Never
        modifies the job's original results (tars, preview pngs, preview
        mp4)."""
        cfg = job.config
        device = str(cfg["device"])
        num_frames = int(job.total_frames or 0)
        imgenc_config_dict = {
            "max_side_length": int(cfg["base_size_px"]),
            "use_square_sizing": not bool(cfg["use_aspect_ratio"]),
        }
        save_masking = job.result_masking()
        staging = job.repair_staging_dir()
        png_dir = job.preview_png_dir()

        vreader = ReversibleLoopingVideoReader(job.video_path)
        try:
            with self._model_lock:
                model, _model_name = self._get_model(
                    cfg["model_path"], device, bool(cfg["use_float32"])
                )

                # load the exemplar banks (same logic as _run_job_frames)
                torch.serialization.add_safe_globals(
                    [SAMVideoObjectResults, SAMVideoBuffer, deque]
                )
                loaded_states = []
                for prompt_path in job.prompt_paths:
                    loaded_data = torch.load(
                        prompt_path, map_location=device, weights_only=False
                    )
                    loaded_states.append(
                        (prompt_path, *unpack_tracking_state(loaded_data))
                    )
                num_obj_buffers = job.num_object_buffers()
                if len(loaded_states) == 1:
                    _path, loaded_objects, _texts = loaded_states[0]
                    memory_list = [None] * num_obj_buffers
                    for objidx, mem in loaded_objects.items():
                        if not isinstance(objidx, int) or not 0 <= objidx < num_obj_buffers:
                            raise ValueError(
                                f"Prompt file contains invalid "
                                f"object-buffer index: {objidx!r}"
                            )
                        memory_list[objidx] = mem
                else:
                    memory_list = self._merge_prompt_states(loaded_states, num_obj_buffers)
                obj_idxs = [
                    i for i in range(num_obj_buffers)
                    if memory_list[i] is not None and memory_list[i].check_has_prompts()
                ]
                if not obj_idxs:
                    raise ValueError(
                        "No valid prompts found in the .pt file(s) - nothing to repair"
                    )
                self._move_memory_to_device(memory_list, device)
                tar_by_obj = self._map_tar_to_objects(job, obj_idxs)
                obj_idxs.sort(key=lambda idx: osp.basename(tar_by_obj[idx]))

                total_track_steps = (
                    sum(len(c["frames"]) for c in clips) * len(obj_idxs)
                )
                track_done = 0
                for clip in clips:
                    if job.cancel_requested():
                        raise RepairCancelled("Repair was cancelled for deletion")
                    frames = clip["frames"]
                    direction = clip["direction"]
                    min_f, max_f = frames[0], frames[-1]
                    seed_f = int(clip["seed_frame"])
                    clip_dir = osp.join(staging, f"clip{clip['index']:02d}")
                    seed_frame = self._read_video_frame(job.video_path, seed_f)
                    if seed_frame is None:
                        raise ValueError(
                            f"Could not read seed frame {seed_f} from the video"
                        )
                    encoded_seed, _, _ = model.encode_image(
                        seed_frame, **imgenc_config_dict
                    )
                    # re-track every object buffer from the seed frame's mask
                    for objidx in obj_idxs:
                        if job.cancel_requested():
                            raise RepairCancelled("Repair was cancelled for deletion")
                        obj_dir = osp.join(clip_dir, f"obj{objidx:02d}")
                        os.makedirs(obj_dir, exist_ok=True)
                        seed_mask = self._read_seed_mask_from_tar(
                            tar_by_obj[objidx], seed_f
                        )
                        if seed_mask is None or not seed_mask.any():
                            if objidx in job.exclusion_buffers:
                                # Keep the original exclusion frames when the
                                # seed has no region from which to re-track it.
                                with tarfile.open(tar_by_obj[objidx], "r") as tar:
                                    for frame_idx in frames:
                                        if job.cancel_requested():
                                            raise RepairCancelled("Repair was cancelled for deletion")
                                        name = f"{frame_idx:08d}.png"
                                        with tar.extractfile(name) as src, open(osp.join(obj_dir, name), "wb") as dst:
                                            shutil.copyfileobj(src, dst)
                                track_done += len(frames)
                                self._set_repair_progress(job, 0.6 * track_done / total_track_steps)
                                continue
                            raise ValueError(
                                f"Object {objidx + 1} has no saved mask pixels on "
                                f"the seed frame {seed_f} of clip {min_f}-{max_f} - "
                                "try the other repair direction"
                            )
                        seed_mem = model.initialize_from_mask(
                            encoded_seed, seed_mask
                        )
                        track_state = SAMVideoObjectResults.create()
                        track_state.prompts_buffer = memory_list[objidx].prompts_buffer
                        track_state.prevframe_buffer.store(seed_f, seed_mem)
                        if direction == "backward":
                            vreader.toggle_reverse_state(True)
                        vreader.set_playback_position(seed_f, is_normalized=False)
                        step_order = (
                            range(min_f, max_f + 1)
                            if direction == "forward"
                            else range(max_f, min_f - 1, -1)
                        )
                        for frame_idx in step_order:
                            if job.cancel_requested():
                                raise RepairCancelled("Repair was cancelled for deletion")
                            _is_paused, got_idx, frame = next(vreader)
                            if got_idx != frame_idx:
                                raise ValueError(
                                    f"Frame read mismatch while repairing "
                                    f"(expected {frame_idx}, got {got_idx})"
                                )
                            encoded_img, _, _ = model.encode_image(
                                frame, **imgenc_config_dict
                            )
                            _obj_score, best_mask_idx, mask_preds, mem_enc, obj_ptr = (
                                model.step_video_masking(
                                    encoded_img, **track_state.to_dict()
                                )
                            )
                            tracked_mask_idx = int(best_mask_idx.squeeze().cpu())
                            track_state.store_frame_result(frame_idx, mem_enc, obj_ptr)
                            save_mask = BaseUIControl.create_hires_mask_uint8(
                                mask_preds, tracked_mask_idx, frame.shape[0:2]
                            )
                            save_frame = save_masking.mask_frame(frame, save_mask)
                            ok, png = cv2.imencode(".png", save_frame)
                            if not ok:
                                raise ValueError(
                                    f"Failed to encode repaired frame {frame_idx}"
                                )
                            with open(
                                osp.join(obj_dir, f"{frame_idx:08d}.png"), "wb"
                            ) as fh:
                                fh.write(png.tobytes())
                            track_done += 1
                            self._set_repair_progress(
                                job, 0.6 * track_done / total_track_steps
                            )
                        vreader.toggle_reverse_state(False)

                    # merge this clip's per-object frames (same overlay order
                    # as Preview)
                    merged_dir = osp.join(clip_dir, "merged")
                    os.makedirs(merged_dir, exist_ok=True)
                    for frame_idx in frames:
                        layers = []
                        for objidx in obj_idxs:
                            data = cv2.imread(
                                osp.join(
                                    clip_dir, f"obj{objidx:02d}", f"{frame_idx:08d}.png"
                                ),
                                cv2.IMREAD_UNCHANGED,
                            )
                            if data is None:
                                raise ValueError(
                                    f"Failed to read repaired frame {frame_idx} "
                                    f"(object {objidx + 1})"
                                )
                            layers.append((objidx, data))
                        merged = self._compose_preview_frame(layers, job.exclusion_buffers)
                        ok, png = cv2.imencode(".png", merged)
                        if not ok:
                            raise ValueError(
                                f"Failed to encode merged repaired frame {frame_idx}"
                            )
                        with open(
                            osp.join(merged_dir, f"{frame_idx:08d}.png"), "wb"
                        ) as fh:
                            fh.write(png.tobytes())

            # metadata for accept / discard (survives a server restart)
            with open(osp.join(staging, "meta.json"), "w", encoding="utf-8") as fh:
                json.dump({
                    "clips": [
                        {
                            "index": c["index"],
                            "frames": c["frames"],
                            "direction": c["direction"],
                            "seed_frame": c["seed_frame"],
                            "status": c["status"],
                        }
                        for c in clips
                    ],
                    "objects": obj_idxs,
                    "created_at": time.time(),
                }, fh)

            try:
                import imageio  # lazy: only needed while encoding
            except ImportError as err:
                raise RuntimeError(
                    "imageio / imageio-ffmpeg is required to encode the "
                    "repair preview mp4"
                ) from err
            n_clips = len(clips)
            for clip in clips:
                if job.cancel_requested():
                    raise RepairCancelled("Repair was cancelled for deletion")
                frames = clip["frames"]
                min_f, max_f = frames[0], frames[-1]
                clip_start = max(0, min_f - REPAIR_CLIP_PAD)
                clip_end = min(num_frames - 1, max_f + REPAIR_CLIP_PAD)
                clip_frames = list(range(clip_start, clip_end + 1))
                merged_dir = osp.join(
                    staging, f"clip{clip['index']:02d}", "merged"
                )
                writer = imageio.get_writer(
                    job.repair_clip_mp4_path(clip["index"]),
                    fps=30, codec="libx264", quality=5,
                    ffmpeg_params=["-movflags", "+faststart"],
                )
                try:
                    for i, frame_idx in enumerate(clip_frames):
                        if job.cancel_requested():
                            raise RepairCancelled("Repair was cancelled for deletion")
                        if min_f <= frame_idx <= max_f:
                            path = osp.join(merged_dir, f"{frame_idx:08d}.png")
                        else:
                            path = osp.join(png_dir, f"{frame_idx:08d}.png")
                        data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                        if data is None or data.ndim < 3:
                            raise ValueError(f"Missing preview frame {frame_idx}")
                        out_frame = data[:, :, :3].copy()
                        alpha = data[..., 3]
                        out_frame[alpha == 0] = 255  # white outside the masked region
                        writer.append_data(cv2.cvtColor(out_frame, cv2.COLOR_BGR2RGB))
                        self._set_repair_progress(
                            job,
                            0.6 + 0.4 * (
                                clip["index"] + (i + 1) / len(clip_frames)
                            ) / n_clips,
                        )
                finally:
                    writer.close()
        finally:
            try:
                vreader.release()
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _repair_clip_dir(job, clip_index):
        """Staging dir holding one clip's per-object + merged frames."""
        return osp.join(job.repair_staging_dir(), f"clip{clip_index:02d}")

    @staticmethod
    def _repair_save_meta(job):
        """Persist the clip list + status (preserving objects / created_at
        when the staging meta exists)."""
        meta_path = osp.join(job.repair_staging_dir(), "meta.json")
        if not osp.isdir(osp.dirname(meta_path)):
            return
        try:
            meta = {}
            if osp.isfile(meta_path):
                with open(meta_path, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
            meta["clips"] = [
                {
                    "index": c["index"],
                    "frames": c["frames"],
                    "direction": c["direction"],
                    "seed_frame": c.get("seed_frame"),
                    "status": c["status"],
                }
                for c in job.repair_clips
            ]
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(meta, fh)
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    def _apply_repair(self, job, clip, objects, rewrite_tar=False,
                      keep_accepting=False):
        """Apply one repair by overwriting only its preview PNG frames.

        The full preview MP4 is intentionally left untouched until the user
        presses Regenerate. Result tars are re-copied only when rewrite_tar
        is True; otherwise the repaired frames are kept as overrides for a
        later preview regeneration.
        """
        clip_index = int(clip["index"])
        frames = list(clip["frames"])
        direction = str(clip["direction"])
        clip_dir = self._repair_clip_dir(job, clip_index)
        merged_dir = osp.join(clip_dir, "merged")
        if rewrite_tar:
            tar_by_obj = self._map_tar_to_objects(job, objects)
            self._set_repair_phase(
                job,
                "Rewriting the result tar - a full copy is needed to replace "
                "the repaired frames, only those change",
            )
            for i, objidx in enumerate(objects):
                self._rewrite_tar_repaired_frames(
                    tar_by_obj[objidx], osp.join(clip_dir, f"obj{objidx:02d}"),
                    frames,
                    progress=lambda p, i=i: self._set_repair_progress(
                        job, 0.50 * (i + p) / len(objects)
                    ),
                    cancel_check=job.cancel_requested,
                )
                self._set_repair_progress(job, 0.50 * (i + 1) / len(objects))
            # the tar now holds the newer frames: drop any stale overrides
            # for them (a previous repair may have been accepted without a
            # tar rewrite)
            overrides_dir = job.repair_overrides_dir()
            for frame_idx in frames:
                stale = osp.join(overrides_dir, f"{frame_idx:08d}.png")
                if osp.isfile(stale):
                    os.remove(stale)
        else:
            self._set_repair_progress(job, 0.05)
        self._set_repair_phase(
            job, "Copying the repaired frames into the preview frames"
        )
        png_dir = job.preview_png_dir()
        if osp.isdir(png_dir):
            for frame_idx in frames:
                src = osp.join(merged_dir, f"{frame_idx:08d}.png")
                if osp.isfile(src):
                    shutil.copyfile(src, osp.join(png_dir, f"{frame_idx:08d}.png"))
        if not rewrite_tar:
            # keep the repaired frames so a later Preview regeneration from
            # the (stale) result tars re-applies this repair
            overrides_dir = job.repair_overrides_dir()
            os.makedirs(overrides_dir, exist_ok=True)
            for frame_idx in frames:
                src = osp.join(merged_dir, f"{frame_idx:08d}.png")
                if osp.isfile(src):
                    shutil.copyfile(
                        src, osp.join(overrides_dir, f"{frame_idx:08d}.png")
                    )
        # Deliberately do not re-encode the complete preview MP4 here.  A
        # short repair only changes these PNGs; the user can later request one
        # explicit Regenerate after accepting all desired clips.
        self._set_repair_progress(job, 0.90)
        shutil.rmtree(clip_dir, ignore_errors=True)
        clip_mp4 = job.repair_clip_mp4_path(clip_index)
        if osp.isfile(clip_mp4):
            try:
                os.remove(clip_mp4)
            except OSError:  # noqa: BLE001
                pass  # non-fatal: it will be replaced by the next repair
        with self._lock:
            clip["status"] = "accepted"
            any_pending = any(
                c["status"] == "pending" for c in job.repair_clips
            )
            job.repair_status = (
                "accepting" if keep_accepting else
                ("ready" if any_pending else "none")
            )
            job.repair_progress = 1.0
            job.repair_error = None
            job.repair_phase = "Applying the next repair clip" if keep_accepting else None
            job.repair_active_clip = None
            job.preview_needs_regen = True
            job.message = (
                f"Repair accepted: {len(frames)} frame(s) of clip "
                f"{frames[0]}-{frames[-1]} rewritten in the result tar(s) + "
                "preview PNGs (regenerate preview video when ready)"
                if rewrite_tar else
                f"Repair accepted: {len(frames)} frame(s) of clip "
                f"{frames[0]}-{frames[-1]} applied to the preview PNGs "
                "(result tar left unchanged; regenerate preview video when ready)"
            )
            if not any_pending:
                # all clips decided: drop the staging entirely
                staging = job.repair_staging_dir()
                if osp.isdir(staging):
                    shutil.rmtree(staging, ignore_errors=True)
                else:
                    self._repair_save_meta(job)
            self._persist_finished()

    def accept_repair(self, job_id, clip_index=0, rewrite_tar=False):
        """Apply one pending repair clip in the background (see
        _apply_repair). rewrite_tar=False (default) skips the slow full
        re-copy of the result tar(s) and only updates the preview frames +
        mp4; the repaired frames are kept as overrides that preview
        regeneration re-applies. Returns the job dict immediately; progress
        is reported via repair_status="accepting" + repair_progress."""
        with self._lock:
            job = self._by_id.get(job_id)
            if job is None:
                raise ValueError(f"No such job: {job_id}")
            if job.status != "done":
                raise ValueError("Only finished jobs support frame repair")
            if job.repair_status == "running":
                raise ValueError("The repair is still running - wait for it to finish")
            if job.repair_status == "accepting" or getattr(job, "_repair_accepting", False):
                raise ValueError("Repair accept is already in progress for this job")
            job._repair_load_meta()
            try:
                clip_index = int(clip_index)
            except (TypeError, ValueError):
                raise ValueError("Missing repair clip index")
            clip = next(
                (
                    c for c in job.repair_clips
                    if int(c["index"]) == clip_index and c["status"] == "pending"
                ),
                None,
            )
            if clip is None:
                raise ValueError(
                    f"No pending repair clip {clip_index} - refresh and try again"
                )
            meta_path = osp.join(job.repair_staging_dir(), "meta.json")
            if not osp.isfile(meta_path):
                raise ValueError("No pending repair to accept - start a repair first")
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            objects = [int(o) for o in meta.get("objects", [])]
            if not objects:
                raise ValueError("Repair metadata is empty - start a repair first")
            job._repair_accepting = True
            job.repair_status = "accepting"
            job.repair_progress = 0.0
            job.repair_error = None
            job.repair_phase = None
            job.repair_active_clip = clip_index
        threading.Thread(
            target=self._run_accept_repair,
            args=(job, clip, objects, bool(rewrite_tar)),
            name=f"seg-repair-accept-{job.job_id}",
            daemon=True,
        ).start()
        return job.to_dict()

    def accept_all_repairs(self, job_id, rewrite_tar=False):
        """Apply every pending repair clip serially in one background task.

        Clips all modify the same preview-PNG directory, so they deliberately
        share one I/O lock rather than racing in parallel. If one fails, the
        completed clips stay accepted and the remaining clips stay retryable.
        """
        with self._lock:
            job = self._by_id.get(job_id)
            if job is None:
                raise ValueError(f"No such job: {job_id}")
            if job.status != "done":
                raise ValueError("Only finished jobs support frame repair")
            if job.repair_status == "running":
                raise ValueError("The repair is still running - wait for it to finish")
            if job.repair_status == "accepting" or getattr(job, "_repair_accepting", False):
                raise ValueError("Repair accept is already in progress for this job")
            job._repair_load_meta()
            clips = [c for c in job.repair_clips if c["status"] == "pending"]
            if not clips:
                raise ValueError("No pending repairs to accept - refresh and try again")
            meta_path = osp.join(job.repair_staging_dir(), "meta.json")
            if not osp.isfile(meta_path):
                raise ValueError("No pending repair to accept - start a repair first")
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            objects = [int(o) for o in meta.get("objects", [])]
            if not objects:
                raise ValueError("Repair metadata is empty - start a repair first")
            job._repair_accepting = True
            job.repair_status = "accepting"
            job.repair_progress = 0.0
            job.repair_error = None
            job.repair_phase = f"Applying 1 of {len(clips)} repair clips"
            job.repair_active_clip = clips[0]["index"]
        threading.Thread(
            target=self._run_accept_all_repairs,
            args=(job, clips, objects, bool(rewrite_tar)),
            name=f"seg-repair-accept-all-{job.job_id}",
            daemon=True,
        ).start()
        return job.to_dict()

    def _run_accept_repair(self, job, clip, objects, rewrite_tar):
        """Background worker for accept_repair. Re-encoding the preview mp4
        can take a while on long videos, so the HTTP request returns right
        away and the UI tracks progress via the job snapshot."""
        try:
            with job._repair_io_lock:
                if job.cancel_requested():
                    raise RepairCancelled("Repair was cancelled for deletion")
                self._apply_repair(job, clip, objects, rewrite_tar)
        except RepairCancelled:
            # Delete waits for this lock before removing artifacts and the job.
            # Do not publish an error/status update for an entry that is gone.
            return
        except Exception as err:  # noqa: BLE001
            traceback.print_exc()
            with self._lock:
                job.repair_error = f"{type(err).__name__}: {err}"
                job.repair_phase = None
                job.repair_active_clip = None
                # keep the pending clips retryable while their staging data
                # is still on disk; otherwise mark the repair failed
                if osp.isfile(osp.join(job.repair_staging_dir(), "meta.json")):
                    any_pending = any(
                        c["status"] == "pending" for c in job.repair_clips
                    )
                    job.repair_status = "ready" if any_pending else "error"
                    if any_pending:
                        job.repair_progress = 1.0
                else:
                    job.repair_status = "error"
        finally:
            with self._lock:
                job._repair_accepting = False

    def _run_accept_all_repairs(self, job, clips, objects, rewrite_tar):
        """Worker counterpart of accept_all_repairs; see its docstring."""
        try:
            with job._repair_io_lock:
                for number, clip in enumerate(clips, start=1):
                    if job.cancel_requested():
                        raise RepairCancelled("Repair was cancelled for deletion")
                    with self._lock:
                        job.repair_status = "accepting"
                        job.repair_progress = (number - 1) / len(clips)
                        job.repair_phase = (
                            f"Applying {number} of {len(clips)} repair clips"
                        )
                        job.repair_active_clip = clip["index"]
                    self._apply_repair(
                        job, clip, objects, rewrite_tar,
                        keep_accepting=number < len(clips),
                    )
                    if number < len(clips):
                        with self._lock:
                            job.repair_status = "accepting"
                            job.repair_progress = number / len(clips)
                            job.repair_phase = (
                                f"Applied {number} of {len(clips)} repair clips"
                            )
                            job.repair_active_clip = clips[number]["index"]
                            self._persist_finished()
        except RepairCancelled:
            return
        except Exception as err:  # noqa: BLE001
            traceback.print_exc()
            with self._lock:
                job.repair_error = f"{type(err).__name__}: {err}"
                job.repair_phase = None
                job.repair_active_clip = None
                if osp.isfile(osp.join(job.repair_staging_dir(), "meta.json")):
                    any_pending = any(
                        c["status"] == "pending" for c in job.repair_clips
                    )
                    job.repair_status = "ready" if any_pending else "error"
                    if any_pending:
                        job.repair_progress = 1.0
                else:
                    job.repair_status = "error"
        finally:
            with self._lock:
                job._repair_accepting = False

    def discard_repair(self, job_id, clip_index=0):
        """Throw away one pending repair clip (original results stay as-is).
        The other clips of the same repair are not affected."""
        with self._lock:
            job = self._by_id.get(job_id)
            if job is None:
                raise ValueError(f"No such job: {job_id}")
            if job.repair_status in ("running", "accepting"):
                raise ValueError(
                    "The repair is still in progress - wait for it to finish"
                )
            job._repair_load_meta()
            try:
                clip_index = int(clip_index)
            except (TypeError, ValueError):
                raise ValueError("Missing repair clip index")
            clip = next(
                (
                    c for c in job.repair_clips
                    if int(c["index"]) == clip_index and c["status"] == "pending"
                ),
                None,
            )
            if clip is None:
                raise ValueError(
                    f"No pending repair clip {clip_index} - refresh and try again"
                )
            clip["status"] = "discarded"
            clip_dir = self._repair_clip_dir(job, clip_index)
            if osp.isdir(clip_dir):
                shutil.rmtree(clip_dir, ignore_errors=True)
            clip_mp4 = job.repair_clip_mp4_path(clip_index)
            if osp.isfile(clip_mp4):
                os.remove(clip_mp4)
            any_pending = any(c["status"] == "pending" for c in job.repair_clips)
            job.repair_status = "ready" if any_pending else "none"
            job.repair_progress = 0.0
            job.repair_error = None
            job.repair_phase = None
            job.repair_active_clip = None
            if any_pending:
                self._repair_save_meta(job)
            else:
                staging = job.repair_staging_dir()
                if osp.isdir(staging):
                    shutil.rmtree(staging, ignore_errors=True)
        return job.to_dict()

    # ------------------------------------------------------------- worker
    def _worker_loop(self):
        while True:
            with self._cond:
                while not self._pending:
                    self._cond.wait()
                job_id = self._pending.popleft()
                job = self._by_id.get(job_id)
                if job is None or job.status != "queued":
                    continue
                job.status = "running"
                job.started_at = time.time()
                job.phase = "loading"
            try:
                self._run_job(job)
            except Exception as err:  # noqa: BLE001
                with self._lock:
                    if job.status == "running":
                        job.status = "error"
                        job.error = f"{type(err).__name__}: {err}"
                        job.finished_at = time.time()
                traceback.print_exc()
            with self._cond:
                # 追加要求1: persist now that the job reached a terminal state
                if job.status in ("done", "error", "cancelled"):
                    self._persist_finished()
                self._cond.notify_all()

    # ------------------------------------------------------------- run one job
    def _run_job(self, job):
        cfg = job.config
        # 1) model
        model, model_name = self._get_model(
            cfg["model_path"], cfg["device"], cfg["use_float32"]
        )
        device = cfg["device"]

        # 2) video (always released, even if the job fails mid-run)
        vreader = ReversibleLoopingVideoReader(job.video_path)
        try:
            self._run_job_frames(job, cfg, model, model_name, device, vreader)
        finally:
            try:
                vreader.release()
            except Exception:  # noqa: BLE001
                pass

    def _run_job_frames(self, job, cfg, model, model_name, device, vreader):
        video_fps = vreader.get_fps() or 30.0
        total_frames = int(vreader.total_frames or 0)

        with self._lock:
            job.total_frames = total_frames
            job.current_frame = 0
            if len(job.prompt_paths) == 1:
                job.message = f"Loading prompts from {osp.basename(job.prompt_path)}..."
            else:
                names = ", ".join(osp.basename(p) for p in job.prompt_paths)
                job.message = (
                    f"Loading prompts from {len(job.prompt_paths)} files: {names}..."
                )

        # 3) prompt state (one or more .pt files)
        torch.serialization.add_safe_globals([SAMVideoObjectResults, SAMVideoBuffer, deque])
        loaded_states = []
        include_buffers = set()
        exclusion_buffers = set()
        for prompt_path in job.prompt_paths:
            loaded_data = torch.load(prompt_path, map_location=device, weights_only=False)
            objects, texts = unpack_tracking_state(loaded_data)
            exclusions = get_exclusion_buffers(loaded_data, objects)
            include_buffers.update(objects.keys() - exclusions)
            exclusion_buffers.update(exclusions)
            loaded_states.append((prompt_path, objects, texts))
        conflicts = include_buffers & exclusion_buffers
        if conflicts:
            slots = ", ".join(str(idx + 1) for idx in sorted(conflicts))
            raise ValueError(f"Prompt files disagree on Include/Exclude roles for buffer(s) {slots}")
        job.exclusion_buffers = exclusion_buffers

        num_obj_buffers = job.num_object_buffers()
        use_pure_text = bool(cfg["pure_text"])
        pure_text_score_threshold = float(cfg["pure_text_score_threshold"])

        # merge per-buffer text prompts across files (first file wins per buffer)
        saved_text_prompts = {}
        for _path, _objects, texts in loaded_states:
            for objidx, text in texts.items():
                saved_text_prompts.setdefault(objidx, text)

        if use_pure_text:
            if model_name != "samv3":
                raise ValueError("--pure_text requires SAM3 model weights")
            if not saved_text_prompts:
                raise ValueError("Prompt files have no per-buffer text prompts for --pure_text")
            for objidx in saved_text_prompts:
                if not isinstance(objidx, int) or not 0 <= objidx < num_obj_buffers:
                    raise ValueError(
                        f"Prompt file contains invalid text-prompt buffer index: {objidx!r}"
                    )

        # rebuild memory_list (merge exemplar banks when several files were given)
        if len(loaded_states) == 1:
            _path, loaded_objects, _texts = loaded_states[0]
            memory_list = [None] * num_obj_buffers
            for objidx, mem in loaded_objects.items():
                if not isinstance(objidx, int) or not 0 <= objidx < num_obj_buffers:
                    raise ValueError(
                        f"Prompt file contains invalid object-buffer index: {objidx!r}"
                    )
                memory_list[objidx] = mem
        else:
            memory_list = self._merge_prompt_states(loaded_states, num_obj_buffers)

        with self._lock:
            if use_pure_text:
                job.message = (
                    f"Pure-text mode: {len(saved_text_prompts)} prompt(s), "
                    f"score >= {pure_text_score_threshold}"
                )
            elif not any(m is not None and m.check_has_prompts() for m in memory_list):
                job.status = "done"
                job.phase = "idle"
                job.message = "No valid prompts found in the .pt file(s) - nothing to segment."
                job.finished_at = time.time()
            else:
                self._move_memory_to_device(memory_list, device)
                # 追加要求1: start the ETA clock right before frame processing
                job.frames_started_at = time.time()
                job.message = f"Segmenting {total_frames} frames..."

        # Early exit: nothing to segment
        with self._lock:
            if job.status != "running":
                vreader.release()
                return

        # 4) masking + ffmpeg + encoder config
        save_masking = job.result_masking()
        use_ffmpeg, ffmpeg_path = verify_ffmpeg_path(cfg.get("ffmpeg"))
        if job.exclusion_buffers:
            # Mask Preview needs the original per-object PNG alpha channels.
            use_ffmpeg = False
        imgenc_config_dict = {
            "max_side_length": int(cfg["base_size_px"]),
            "use_square_sizing": not bool(cfg["use_aspect_ratio"]),
        }

        detector_model = model.make_detector_model() if use_pure_text else None
        objiter = list(range(num_obj_buffers))
        savebuffers_list = [SaveBufferData.create() for _ in objiter]

        vreader.pause(False)
        prev_real_idx = -1

        def _cancelled():
            return job._cancel_requested

        def _tick(n):
            with self._lock:
                if job.status == "running":
                    job.phase = "running"
                    job.current_frame = n
                    if total_frames > 0:
                        job.message = (
                            f"Segmenting frame {n}/{total_frames} "
                            f"({100.0 * n / total_frames:.0f}%)"
                        )

        with torch.inference_mode(), self._model_lock:
            for is_paused, frame_idx, frame in vreader:
                if _cancelled():
                    break
                real_frame_idx = frame_idx - 1
                if real_frame_idx < 0:
                    continue
                if real_frame_idx < prev_real_idx:
                    break
                prev_real_idx = real_frame_idx

                if use_pure_text:
                    self._seg_pure_text_frame(
                        detector_model, save_masking, saved_text_prompts,
                        imgenc_config_dict, pure_text_score_threshold,
                        savebuffers_list, frame, real_frame_idx,
                        transparent_empty=bool(job.exclusion_buffers),
                    )
                else:
                    self._seg_track_frame(
                        model, memory_list, objiter, save_masking,
                        imgenc_config_dict, savebuffers_list, frame,
                        frame_idx, real_frame_idx,
                    )
                _tick(real_frame_idx + 1)

        # 5) save buffered results (skip if cancelled)
        cancelled = _cancelled()
        with self._lock:
            if cancelled:
                job.status = "cancelled"
                job.phase = "idle"
                job.message = "Cancelled"
                job.finished_at = time.time()
            else:
                job.phase = "saving"
                job.message = "Saving segmentation results..."

        if not cancelled:
            with self._lock:
                job.saved_paths = self._save_results(
                    job.video_path, video_fps, savebuffers_list,
                    ffmpeg_path, use_ffmpeg,
                )
            with self._lock:
                job.status = "done"
                job.phase = "idle"
                n_saved = len(job.saved_paths)
                job.message = (
                    f"Done. Saved {n_saved} result file(s)."
                    if n_saved else "Done. (no tracked objects produced output)"
                )
                job.finished_at = time.time()
                # Auto-enqueue the mask preview: when the job has tar results,
                # its preview generation joins the same FIFO queue (shown as a
                # 0% ring until its turn). Jobs saved as mp4 have nothing to
                # preview, so they are skipped.
                if any(osp.isfile(p) for p in job.tar_result_paths()):
                    self._enqueue_preview_locked(job)
                    job.message += " Mask preview queued."
        else:
            job.saved_paths = []

    # ------------------------------------------------------------- per-frame helpers
    @staticmethod
    def _move_memory_to_device(memory_list, device):
        for mem in memory_list:
            if mem is None:
                continue
            if hasattr(mem, "mem_encs"):
                mem.mem_encs = [t.to(device) for t in mem.mem_encs]
            if hasattr(mem, "obj_ptrs"):
                mem.obj_ptrs = [t.to(device) for t in mem.obj_ptrs]
            if hasattr(mem, "mask_preds"):
                mem.mask_preds = [t.to(device) for t in mem.mask_preds]

    @staticmethod
    def _merge_prompt_states(loaded_states, num_obj_buffers):
        """Merge several .pt prompt states into one memory_list.

        All files must describe the same object(s): per buffer index their
        prompt exemplars (idx / memory / pointer deques) are concatenated,
        capped at the prompts_buffer maxlen. Each file's prevframe_buffer is
        dropped - it holds stale 'recent frames' from its own source video,
        and the tracker cold-starts fine with prompt memories only.
        """
        buffers_by_obj = {}
        for path, objects, _texts in loaded_states:
            for objidx, mem in objects.items():
                if not isinstance(objidx, int) or not 0 <= objidx < num_obj_buffers:
                    raise ValueError(
                        f"Prompt file {osp.basename(path)} contains invalid "
                        f"object-buffer index: {objidx!r}"
                    )
                buffers_by_obj.setdefault(objidx, []).append(mem)

        memory_list = [None] * num_obj_buffers
        for objidx, mems in buffers_by_obj.items():
            merged = SAMVideoObjectResults.create()
            idx_max = merged.prompts_buffer.idx.maxlen
            mem_max = merged.prompts_buffer.memory_history.maxlen
            ptr_max = merged.prompts_buffer.pointer_history.maxlen
            idx_all, mem_all, ptr_all = [], [], []
            for mem in mems:
                pb = mem.prompts_buffer
                idx_all.extend(pb.idx)
                mem_all.extend(pb.memory_history)
                ptr_all.extend(pb.pointer_history)
            merged.prompts_buffer.idx = deque(idx_all[:idx_max], maxlen=idx_max)
            merged.prompts_buffer.memory_history = deque(
                mem_all[:mem_max], maxlen=mem_max
            )
            merged.prompts_buffer.pointer_history = deque(
                ptr_all[:ptr_max], maxlen=ptr_max
            )
            memory_list[objidx] = merged
        return memory_list

    def _seg_track_frame(self, model, memory_list, objiter, save_masking,
                         imgenc_config_dict, savebuffers_list, frame,
                         frame_idx, real_frame_idx):
        encoded_img, _, _ = model.encode_image(frame, **imgenc_config_dict)
        for objidx in objiter:
            if not memory_list[objidx]:
                continue
            if not memory_list[objidx].check_has_prompts():
                continue
            obj_score, best_mask_idx, mask_preds, mem_enc, obj_ptr = model.step_video_masking(
                encoded_img, **memory_list[objidx].to_dict()
            )
            tracked_mask_idx = int(best_mask_idx.squeeze().cpu())
            # store history for the next frame
            memory_list[objidx].store_frame_result(frame_idx, mem_enc, obj_ptr)
            save_mask = BaseUIControl.create_hires_mask_uint8(
                mask_preds, tracked_mask_idx, frame.shape[0:2]
            )
            save_frame = save_masking.mask_frame(frame, save_mask)
            ok, png = cv2.imencode(".png", save_frame)
            if ok:
                savebuffers_list[objidx].png_per_frame_dict[real_frame_idx] = png

    def _seg_pure_text_frame(self, detector_model, save_masking, saved_text_prompts,
                             imgenc_config_dict, pure_text_score_threshold,
                             savebuffers_list, frame, real_frame_idx, *, transparent_empty=False):
        detection_img, _, _ = detector_model.encode_detection_image(
            frame, **imgenc_config_dict
        )
        mask_by_text_prompt = {}
        empty_png = None
        for objidx, text_prompt in saved_text_prompts.items():
            if text_prompt not in mask_by_text_prompt:
                encoded_exemplars = detector_model.encode_exemplars(
                    detection_img, text=text_prompt
                )
                detection_results = detector_model.generate_detections(
                    detection_img, encoded_exemplars
                )
                detected_masks, _, detected_scores, _ = detector_model.filter_results(
                    *detection_results, score_threshold=pure_text_score_threshold
                )
                if detected_masks is None or detected_masks.shape[0] == 0:
                    mask_by_text_prompt[text_prompt] = None
                else:
                    best_detection_idx = int(detected_scores.flatten().argmax())
                    mask_by_text_prompt[text_prompt] = make_hires_mask_uint8(
                        detected_masks[best_detection_idx], frame.shape[0:2]
                    )
            save_mask = mask_by_text_prompt[text_prompt]
            if save_mask is None:
                if empty_png is None:
                    empty_mask = np.zeros(frame.shape[0:2], dtype=np.uint8)
                    empty_frame = np.zeros_like(save_masking.mask_frame(frame, empty_mask))
                    if not transparent_empty and empty_frame.ndim == 3 and empty_frame.shape[2] == 4:
                        empty_frame[:, :, 3] = 255
                    ok, empty_png = cv2.imencode(".png", empty_frame)
                    if not ok:
                        empty_png = None
                if empty_png is not None:
                    savebuffers_list[objidx].png_per_frame_dict[real_frame_idx] = empty_png
            else:
                save_frame = save_masking.mask_frame(frame, save_mask)
                ok, png = cv2.imencode(".png", save_frame)
                if ok:
                    savebuffers_list[objidx].png_per_frame_dict[real_frame_idx] = png

    def _save_results(self, video_path, video_fps, savebuffers_list, ffmpeg_path, use_ffmpeg):
        """Save each object's buffered frames (ffmpeg mp4, tar fallback). Returns paths."""
        saved = []
        for objidx, savebuffer in enumerate(savebuffers_list):
            png_per_frame_dict = savebuffer.png_per_frame_dict
            if len(png_per_frame_dict) == 0:
                continue
            save_folder, save_idx = get_save_name(video_path, "run_video")
            min_fidx, max_fidx = min(png_per_frame_dict.keys()), max(png_per_frame_dict.keys())
            save_name = f"{save_idx}_obj{1 + objidx}_{min_fidx}_to_{max_fidx}_frames"
            save_path_no_ext = osp.join(save_folder, save_name)
            saved_path = None
            if use_ffmpeg:
                ok_save, save_path = save_video_stream(
                    ffmpeg_path, save_path_no_ext, video_fps, png_per_frame_dict,
                    print_progress_indicator=False,
                )
                if ok_save:
                    saved_path = save_path
                else:
                    use_ffmpeg = False  # fall back to tarfile for subsequent objects
            if not use_ffmpeg:
                saved_path = save_video_frames(save_path_no_ext, png_per_frame_dict)
            if saved_path:
                saved.append(saved_path)
        return saved



# Global segmentation queue (single worker; started in main())
SEG_QUEUE = SegmentationQueue()


SEG_PT_EXTS = {".pt", ".pth", ".bin", ".ckpt"}


def list_dir_seg(base_path, kind="video"):
    """List directories + files for the segmentation browse dialog.

    kind:
      'pt'    -> subdirectories + .pt/.pth model/state files
      'video' -> subdirectories + video files
      'dir'   -> subdirectories only (for picking a videos folder)
    """
    base_path = SESSION._resolve_path(base_path) if base_path else os.getcwd()
    if not osp.isdir(base_path):
        raise FileNotFoundError(f"Not a directory: {base_path}")
    entries = []
    for name in sorted(os.listdir(base_path), key=str.lower):
        if name.startswith("."):
            continue
        full = osp.join(base_path, name)
        if osp.isdir(full):
            entries.append({"name": name, "is_dir": True})
        else:
            ext = osp.splitext(name)[1].lower()
            if kind == "pt" and ext in SEG_PT_EXTS:
                entries.append({"name": name, "is_dir": False})
            elif kind == "video" and ext in VIDEO_EXTS:
                entries.append({"name": name, "is_dir": False})
            elif kind == "dir":
                pass  # only directories
            else:
                entries.append({"name": name, "is_dir": False})
    parent = osp.dirname(base_path)
    return {
        "path": base_path,
        "parent": parent if parent != base_path else None,
        "entries": entries,
    }


# ---------------------------------------------------------------------------------------------------------------------
# %% File browser helper


def list_dir(base_path):
    """List subdirectories + video files for the interactive Open dialog."""
    base_path = SESSION._resolve_path(base_path) if base_path else os.getcwd()
    if not osp.isdir(base_path):
        raise FileNotFoundError(f"Not a directory: {base_path}")
    entries = []
    for name in sorted(os.listdir(base_path), key=str.lower):
        if name.startswith("."):
            continue
        full = osp.join(base_path, name)
        if osp.isdir(full):
            entries.append({"name": name, "is_dir": True})
        else:
            ext = osp.splitext(name)[1].lower()
            if ext in VIDEO_EXTS:
                entries.append({"name": name, "is_dir": False})
    parent = osp.dirname(base_path)
    return {
        "path": base_path,
        "parent": parent if parent != base_path else None,
        "entries": entries,
    }


# ---------------------------------------------------------------------------------------------------------------------
# %% HTTP handler


class Handler(BaseHTTPRequestHandler):
    server_version = "MuggledSAMWebUI/1.0"
    session = SESSION

    # --- plumbing -----------------------------------------------------------

    def log_message(self, fmt, *args):  # keep the console clean
        pass

    def _send_json(self, payload, status=200):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path, content_type):
        with open(path, "rb") as fh:
            data = fh.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        # Never let the browser keep a stale copy of our JS/HTML/CSS, or a
        # plain reload keeps running old client code after we edit it.
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(data)

    def _send_file_range(self, path, content_type):
        """Stream a file with HTTP Range support (needed for <video> seeking)."""
        with open(path, "rb") as fh:
            # Regeneration can replace the path while a client streams the old
            # MP4. Get the size and bytes from the same open file.
            size = os.fstat(fh.fileno()).st_size
            bounds = None
            range_header = self.headers.get("Range")
            if size and range_header and range_header.startswith("bytes="):
                try:
                    start_str, _, end_str = range_header[len("bytes="):].partition("-")
                    start = int(start_str) if start_str else 0
                    end = int(end_str) if end_str else size - 1
                    start = max(0, min(start, size - 1))
                    end = max(start, min(end, size - 1))
                    bounds = (start, end)
                except (ValueError, OverflowError):
                    pass  # fall back to a full-body response
            self.send_response(206 if bounds else 200)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            length = size
            if bounds:
                start, end = bounds
                length = end - start + 1
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not bounds:
                shutil.copyfileobj(fh, self.wfile, length=1024 * 1024)
                return
            fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        try:
            body = json.loads(raw.decode("utf-8"))
            return body if isinstance(body, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def _api_upload_check(self, body):
        """Report which files under <repo>/videos/<name> already exist."""
        name = _validate_upload_dirname(body.get("name"))
        files = body.get("files") or []
        if not isinstance(files, list):
            raise ValueError("files must be a list")
        dest_root = osp.realpath(UPLOAD_ROOT)
        dest_dir = osp.realpath(osp.join(UPLOAD_ROOT, name))
        if osp.commonpath([dest_root, dest_dir]) != dest_root:
            raise ValueError(f"Invalid upload folder name: {name!r}")
        existing = []
        for rel in files[:2000]:
            rel = _validate_upload_relpath(rel)
            target = osp.realpath(osp.join(dest_dir, rel))
            if osp.commonpath([dest_dir, target]) != dest_dir:
                raise ValueError(f"Invalid upload file path: {rel!r}")
            if osp.isfile(target):
                existing.append(rel)
        return {"existing": existing}

    def _api_upload_dir(self, name):
        """Create <repo>/videos/<name> for an 'Upload video dir' run."""
        name = _validate_upload_dirname(name)
        dest_root = osp.realpath(UPLOAD_ROOT)
        dest = osp.realpath(osp.join(UPLOAD_ROOT, name))
        if osp.commonpath([dest_root, dest]) != dest_root:
            raise ValueError(f"Invalid upload folder name: {name!r}")
        with _UPLOAD_LOCK:
            os.makedirs(dest, exist_ok=True)
        return dest

    def _api_upload_file(self):
        """Write one raw-body upload to <repo>/videos/<dir>/<relpath>.

        The file is written to a .part temp file and renamed only after all
        Content-Length bytes have been received, so an interrupted upload
        never leaves a corrupt half file behind.
        """
        name = _validate_upload_dirname(self.headers.get("X-Upload-Dir"))
        rel = _validate_upload_relpath(self.headers.get("X-Upload-RelPath"))
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length <= 0:
            raise ValueError("Empty upload body")
        dest_root = osp.realpath(UPLOAD_ROOT)
        dest_dir = osp.realpath(osp.join(UPLOAD_ROOT, name))
        if osp.commonpath([dest_root, dest_dir]) != dest_root:
            raise ValueError(f"Invalid upload folder name: {name!r}")
        target = osp.realpath(osp.join(dest_dir, rel))
        if osp.commonpath([dest_dir, target]) != dest_dir:
            raise ValueError(f"Invalid upload file path: {rel!r}")
        tmp = target + ".part"
        with _UPLOAD_LOCK:
            os.makedirs(osp.dirname(target), exist_ok=True)
            try:
                with open(tmp, "wb") as fh:
                    remaining = length
                    while remaining > 0:
                        chunk = self.rfile.read(min(8 * 1024 * 1024, remaining))
                        if not chunk:
                            break
                        fh.write(chunk)
                        remaining -= len(chunk)
                if remaining > 0:
                    raise IOError("Upload interrupted: incomplete body")
                os.replace(tmp, target)
            except Exception:
                if osp.exists(tmp):
                    os.remove(tmp)
                raise
        self._log_upload(f"Uploaded videos/{name}/{rel} ({length} bytes)")
        return {"ok": True, "path": target, "size": length}

    def _log_upload(self, msg):
        try:
            self.session._log(msg)
        except Exception:  # noqa: BLE001
            pass

    def _handle(self, method):
        try:
            parsed = urlparse(self.path)
            route = parsed.path if len(parsed.path) > 1 else "/"
            qs = parse_qs(parsed.query)
            # /api/upload_file carries a raw binary body; read it in the route
            body = None
            if method == "POST":
                if route != "/api/upload_file":
                    body = self._read_body()

            if method == "GET":
                self._route_get(route, qs)
            elif method == "POST":
                self._route_post(route, body)
            else:
                self._send_json({"ok": False, "error": "Method not allowed"}, status=405)
            self.session.last_error = None
        except BrokenPipeError:
            pass
        except Exception as err:  # noqa: BLE001
            traceback.print_exc()
            self.session.last_error = str(err)
            try:
                self._send_json({"ok": False, "error": str(err)}, status=500)
            except Exception:  # noqa: BLE001
                pass

    # --- GET routes ---------------------------------------------------------

    def _route_get(self, route, qs):
        static_dir = osp.join(osp.dirname(osp.abspath(__file__)), "static")
        if route == "/":
            return self._send_file(osp.join(static_dir, "index.html"), "text/html; charset=utf-8")
        if route == "/style.css":
            return self._send_file(osp.join(static_dir, "style.css"), "text/css; charset=utf-8")
        if route == "/app.js":
            return self._send_file(osp.join(static_dir, "app.js"), "application/javascript; charset=utf-8")
        if route == "/api/health":
            return self._send_json({"ok": True})
        if route == "/api/status":
            return self._send_json(self.session.status_dict())
        if route == "/api/dirs":
            path = (qs.get("path") or [os.getcwd()])[0]
            return self._send_json({"ok": True, **list_dir(path)})
        if route == "/api/frame":
            advance = (qs.get("advance") or ["0"])[0] in ("1", "true", "True")
            return self._send_json(self.session.display(advance=advance))
        if route == "/api/seg/queue":
            return self._send_json(SEG_QUEUE.status())
        if route == "/api/seg/preview_video":
            job_id = (qs.get("job_id") or [""])[0]
            job = SEG_QUEUE.get_job(job_id)
            mp4 = job.preview_mp4_path() if job is not None else None
            if job is None or job.status != "done" or not mp4 or not osp.isfile(mp4):
                return self._send_json(
                    {"ok": False, "error": "Preview video not found (press Preview to generate it first)"},
                    status=404,
                )
            return self._send_file_range(mp4, "video/mp4")
        if route == "/api/seg/repair_video":
            job_id = (qs.get("job_id") or [""])[0]
            clip_raw = (qs.get("clip") or ["0"])[0]
            job = SEG_QUEUE.get_job(job_id)
            mp4 = None
            if job is not None:
                try:
                    clip_index = int(clip_raw)
                except ValueError:
                    clip_index = 0
                mp4 = job.repair_clip_mp4_path(clip_index)
            if job is None or job.status != "done" or not mp4 or not osp.isfile(mp4):
                return self._send_json(
                    {"ok": False, "error": "Repair preview video not found (start a repair first)"},
                    status=404,
                )
            return self._send_file_range(mp4, "video/mp4")
        if route == "/api/seg/repair_frame":
            job_id = (qs.get("job_id") or [""])[0]
            raw_frame = (qs.get("frame") or [""])[0]
            job = SEG_QUEUE.get_job(job_id)
            try:
                frame_idx = int(raw_frame)
            except (TypeError, ValueError):
                frame_idx = -1
            if (
                job is None
                or job.status != "done"
                or frame_idx < 0
                or frame_idx >= int(job.total_frames or 0)
            ):
                return self._send_json({"ok": False, "error": "Preview frame not found"}, status=404)
            png = osp.join(job.preview_png_dir(), f"{frame_idx:08d}.png")
            if not osp.isfile(png):
                return self._send_json({"ok": False, "error": "Preview frame not found"}, status=404)
            return self._send_file(png, "image/png")
        if route == "/api/seg/browse":
            path = (qs.get("path") or [""])[0]
            kind = (qs.get("kind") or ["video"])[0]
            return self._send_json({"ok": True, **list_dir_seg(path, kind)})
        self._send_json({"ok": False, "error": f"No such route: {route}"}, status=404)

    # --- POST routes --------------------------------------------------------

    def _route_post(self, route, body):
        s = self.session
        if route == "/api/config":
            cfg, need_reopen = s.set_config(body)
            return self._send_json({"ok": True, "config": cfg, "need_reopen": need_reopen})
        if route == "/api/open":
            status = s.open(video_path=body.get("path"), use_webcam=body.get("webcam"))
            return self._send_json(status)
        if route == "/api/close":
            s.close()
            return self._send_json({"ok": True})
        if route == "/api/seek":
            return self._send_json(s.seek(body.get("frame", 0)))
        if route == "/api/step":
            return self._send_json(s.step(body.get("n", 1)))
        if route == "/api/play":
            return self._send_json(s.set_play(body.get("playing", True)))
        if route == "/api/reverse":
            return self._send_json(s.set_reverse(body.get("reversed", True)))
        if route == "/api/prompt":
            return self._send_json(s.add_prompt(
                body.get("type"), x=body.get("x"), y=body.get("y"),
                x2=body.get("x2"), y2=body.get("y2"),
            ))
        if route == "/api/set_prompts":
            return self._send_json(s.set_prompts(
                body.get("boxes"), body.get("fg"), body.get("bg"),
            ))
        if route == "/api/select_mask":
            return self._send_json(s.select_mask(body.get("idx", 1)))
        if route == "/api/store_prompt":
            return self._send_json(s.store_prompt(buffer=body.get("buffer")))
        if route == "/api/undo_prompt":
            return self._send_json(s.undo_prompt(buffer=body.get("buffer")))
        if route == "/api/clear_prompts":
            return self._send_json(s.clear_prompts(buffer=body.get("buffer")))
        if route == "/api/clear_history":
            return self._send_json(s.clear_history(buffer=body.get("buffer")))
        if route == "/api/select_buffer":
            return self._send_json(s.select_buffer(body.get("idx", 0)))
        if route == "/api/toggle":
            return self._send_json(s.toggle(body.get("name")))
        if route == "/api/text_prompt":
            return self._send_json(s.set_text_prompt(body.get("text"), buffer=body.get("buffer")))
        if route == "/api/reuse_text_prompt":
            return self._send_json(s.reuse_text_prompt(buffer=body.get("buffer")))
        if route == "/api/save_buffer":
            return self._send_json(s.save_buffer(buffer=body.get("buffer")))
        if route == "/api/clear_buffer":
            return self._send_json(s.clear_buffer(buffer=body.get("buffer")))
        if route == "/api/save_state":
            return self._send_json(s.save_state())
        if route == "/api/crop":
            return self._send_json(s.set_crop(body.get("tlbr")))
        if route == "/api/upload_check":
            return self._send_json(self._api_upload_check(body))
        if route == "/api/upload_dir":
            dest = self._api_upload_dir(body.get("name"))
            return self._send_json({"ok": True, "path": dest})
        if route == "/api/upload_file":
            return self._send_json(self._api_upload_file())
        if route == "/api/seg/submit":
            jobs = SEG_QUEUE.submit(
                body.get("kind", "video"),
                prompt_path=body.get("prompt_path"),
                prompt_paths=body.get("prompt_paths"),
                video_path=body.get("video_path"),
                video_paths=body.get("video_paths"),
                input_dir=body.get("input_dir"),
                config=body.get("config"),
            )
            return self._send_json({"ok": True, "jobs": jobs})
        if route == "/api/seg/cancel":
            job = SEG_QUEUE.cancel(body.get("job_id"))
            return self._send_json({"ok": True, "job": job})
        if route == "/api/seg/clear":
            return self._send_json({"ok": True, **SEG_QUEUE.clear_all()})
        if route == "/api/seg/delete_job":
            job = SEG_QUEUE.delete_job(body.get("job_id"))
            return self._send_json({"ok": True, "job": job})
        if route == "/api/seg/preview":
            job, queued = SEG_QUEUE.start_preview(body.get("job_id"))
            return self._send_json({"ok": True, "job": job, "queued": queued})
        if route == "/api/seg/repair":
            job = SEG_QUEUE.start_repair(body.get("job_id"), body.get("clips"))
            return self._send_json({"ok": True, "job": job})
        if route == "/api/seg/repair/accept":
            job = SEG_QUEUE.accept_repair(
                body.get("job_id"),
                int(body.get("clip", 0)),
                bool(body.get("rewrite_tar", False)),
            )
            return self._send_json({"ok": True, "job": job})
        if route == "/api/seg/repair/accept_all":
            job = SEG_QUEUE.accept_all_repairs(
                body.get("job_id"), bool(body.get("rewrite_tar", False))
            )
            return self._send_json({"ok": True, "job": job})
        if route == "/api/seg/repair/discard":
            job = SEG_QUEUE.discard_repair(
                body.get("job_id"), int(body.get("clip", 0))
            )
            return self._send_json({"ok": True, "job": job})
        if route == "/api/seg/accept":
            job = SEG_QUEUE.accept_job(body.get("job_id"))
            return self._send_json({"ok": True, "job": job})
        if route == "/api/seg/delete":
            return self._send_json(SEG_QUEUE.delete_artifacts(body.get("job_id")))
        self._send_json({"ok": False, "error": f"No such route: {route}"}, status=404)

    # --- verb entrypoints ----------------------------------------------------

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")


# ---------------------------------------------------------------------------------------------------------------------
# %% Main


def _ensure_self_signed(cert_path, key_path):
    """Create (or reuse) a self-signed cert via the openssl CLI so the page can
    be served over HTTPS. Chrome only exposes the fast directory picker
    (showDirectoryPicker) in a secure context; over plain http the
    webkitdirectory fallback is used instead, and that one scans every
    subfolder of the picked folder - which hangs on large trees."""
    import subprocess
    os.makedirs(osp.dirname(cert_path), exist_ok=True)
    if osp.exists(cert_path) and osp.exists(key_path):
        return
    cmd = [
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
        "-keyout", key_path, "-out", cert_path, "-days", "3650",
        "-subj", "/CN=muggled-sam-webui",
        "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1",
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def main():
    parser = argparse.ArgumentParser(
        description="Muggled SAM Web UI (Prompt Authoring + Video Segmentation)"
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"Port to serve on (default: {DEFAULT_PORT})")
    parser.add_argument("--host", type=str, default=DEFAULT_HOST,
                        help=f"Host to bind to (default: {DEFAULT_HOST}, i.e. any IP)")
    parser.add_argument("--https", action="store_true",
                        help="Serve over HTTPS with an auto-generated self-signed cert. "
                             "Needed for Chrome's fast folder picker when connecting "
                             "from another machine over plain http.")
    args = parser.parse_args()

    # Run from the repo root so relative paths (./model_weights, ./tracking_states)
    # behave exactly like in the original script
    os.chdir(_REPO_ROOT)

    # Start the background video-segmentation task queue (Task 2)
    SEG_QUEUE.start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True

    scheme = "http"
    if args.https:
        import ssl
        cert_dir = osp.join(_REPO_ROOT, ".webui_ssl")
        cert_path = osp.join(cert_dir, "cert.pem")
        key_path = osp.join(cert_dir, "key.pem")
        _ensure_self_signed(cert_path, key_path)
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(cert_path, key_path)
        server.socket = ssl_ctx.wrap_socket(server.socket, server_side=True)
        scheme = "https"

    display_host = "0.0.0.0" if args.host == "0.0.0.0" else args.host
    print(f"Web UI running at {scheme}://{display_host}:{args.port}/  (any IP can connect)")
    if scheme == "https":
        print("  Self-signed cert: browsers show a warning page once - accept it to continue.")
    print(f"  Repo root: {_REPO_ROOT}")
    print(f"  Tracking state saves go to: {STATE_SAVE_DIR}/<video_stem>.pt")
    print(f"  Uploaded video folders go to: {UPLOAD_ROOT}/<folder_name>/")
    print(f"  Segmentation results go to: <repo_root>/saved_images/run_video/<video_stem>/")
    print(f"  Finished segmentation jobs persist in: {JOB_HISTORY_FILE}")
    print(f"  Mask previews: {MASK_PNG_ROOT}/.jobs/<video_name>_<artifact_id>/frames/ and preview.mp4")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
