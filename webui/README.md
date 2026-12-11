# Muggled SAM Web UI

A single-page web app with two tabs (run from any browser on the network):

- **Prompt Authoring** — reproduces the functionality and parameters of
  `save_prompts_run_video.py` (interactive prompt labeling + save tracking state).
- **Video Segmentation** — submit queued segmentation jobs that reproduce
  `load_prompts_run_video.py` / `load_prompts_run_dir.py` (apply a saved `.pt`
  to one video, or to every `.mp4` in a folder), with live per-video progress.

Both tabs stay mounted, so switching between them never loses state (an open
video + prompts on the authoring side, submitted jobs + progress on the
segmentation side).

## Differences from the script (per `task.md`)

- **Open button** replaces `--input_video xxx.mp4`: it opens an interactive
  file browser for files **on the server** running this page (not a local
  browser upload). A "webcam" checkbox covers `-cam`.
- **Save button** saves `./tracking_states/<video_stem>.pt` (repo root; the
  folder is created if missing), e.g. `clip.mp4` -> `tracking_states/clip.pt`
  (webcam -> `tracking_states/webcam.pt`). In the script this happened
  automatically when the display window closed.

Everything else mirrors the script: the same model calls
(`encode_image` / `encode_prompts` / `generate_masks` /
`initialize_video_masking` / `step_video_masking`), the same per-frame
tracking/recording logic, the same buffer save (ffmpeg mp4 with tarfile
fallback), and all command-line parameters (see Settings panel mapping below).

## Running

The web layer is pure Python standard library, but the model code needs the
same dependencies as the script (torch, opencv, numpy). From the repository
root:

```bash
# activate an environment that has torch / cv2 / numpy, e.g.:
conda activate wu

python webui/server.py
# optional: python webui/server.py --port 8765 --host 0.0.0.0
```

Then open `http://<server-host>:8765/` in a browser.
The server binds `0.0.0.0` by default, so any IP on the network can connect.

`main()` does `os.chdir(repo_root)` before serving, so relative paths behave
exactly like in the script:

- model weights: `./model_weights/sam3.pt` (override with `Model path` in Settings)
- saved tracking state: `./tracking_states/<video_stem>.pt` (repo root, folder created on demand)
- saved buffer recordings: `./saved_images/run_video/...`
- uploaded video folders: `./videos/<picked folder name>/` (folder created on demand)

## Usage (mirrors the script's UI)

1. Click **Open**, browse the server filesystem, pick a video (or tick webcam),
   then click **Open** again. The model loads and the first frame is shown.
2. Draw prompts on the frame:
   - **Hover** tool: a click places a foreground point (then switches to FG,
     like the script's hover behavior);
   - **Box** tool: drag a bounding box;
   - **FG Point / BG Point**: add points;
   - **Undo Last** (`Ctrl/Cmd+Z`): undo the last placed box or point
     (repeatable; only affects working prompts, not stored ones);
   - **Clear**: wipe all working prompts.
   The 4 mask previews update live; select one with the preview buttons or
   `↑`/`↓`.
3. **Store Prompt** (`Tab`) stores the current prompts (or the selected text
   candidate) as a tracking prompt for the selected buffer.
4. **Play/Pause** (space, the script's Track button) starts/stops tracking.
   Playback runs at the speed the model allows (the script paces its display
   window at 60 fps). Tracking auto-pauses at the last frame.
5. **Buffers** (`v`/`b`): each buffer holds one tracked object. The default
   groups are **Include 1–4** and **Exclude 1–4**. Mark an object in an Exclude
   slot to subtract its region when generating a Mask Preview. Switching
   buffers clears working prompts.
   **Enable Recording** records the masked frames of tracked buffers into
   memory; **Save Buffer** writes them out (ffmpeg mp4 if an ffmpeg path is
   configured, otherwise a tarfile of PNGs), and **Clear Buffer** wipes them.
6. **Upload video dir** (right of Open/Save/Close): opens a local folder
   picker (folders only, Chromium `showDirectoryPicker`, `webkitdirectory`
   input fallback), then uploads the top-level video files to
   `./videos/<picked folder name>/` on the server. It skips subfolders and
   filenames beginning with `.`. The collapsible progress panel in the bottom
   right shows the current file and any queued folders. Click **Upload video
   dir** again to add a folder while an upload is running. Folders upload one
   at a time in the order they were added. Use **Cancel current** to stop the
   active folder or **Remove** to take a waiting folder out of the queue. You
   can keep using either tab during the upload. To open an uploaded clip,
   click **Open** and browse into `videos/`.
7. **Save** (or `g`) writes `./tracking_states/<video_stem>.pt` with the
   tracking state of every buffer that has prompts, including text prompts
   and which buffers are marked Exclude.
   **Close** (`q`) saves state first, then releases the video — the same as
   quitting the script's window.

### Text prompts (SAM3 only)

**Set Text Prompt** runs the detector on the current frame and shows up to 4
candidate masks (min foreground size `max(32, H*W//2000)`, top-4 by score).
Select a candidate, then click **Store Prompt**. **Reuse Text Prompt**
re-runs this buffer's stored phrase on the current frame.

### Crop

Enable `--crop` in Settings, then use the **Crop** tool to drag a rectangle
on the frame and click **Apply Crop** (the script shows a crop window at
startup; the web version does the same thing interactively on the first frame).

## Settings panel = script command-line parameters

| Setting (panel) | Script flag |
| --- | --- |
| Model path | `-m / --model_path` (default `./model_weights/sam3.pt`) |
| Image path | `-i / --image_path` (kept for parity; unused for videos) |
| Device | `-d / --device` |
| Use float32 | `-f32 / --use_float32` |
| Use aspect ratio | `-ar / --use_aspect_ratio` |
| Base size px | `-b / --base_size_px` |
| Display size | `-s / --display_size` |
| Include buffers | `-n / --num_buffers` (plus four Exclude slots in the Web UI) |
| Max memories | `--max_memories` |
| Max pointers | `--max_pointers` |
| Keep bad objscores | `--keep_bad_objscores` |
| Keep history on new prompts | `--keep_history_on_new_prompts` (always-on in the CLI) |
| Object score threshold | `--objscore_threshold` |
| Hide info | `--hide_info` |
| Use webcam | `-cam / --use_webcam` |
| Disable save | `-nosave / --disable_save` |
| FFmpeg path | `--ffmpeg` (empty = save tarfiles; e.g. `ffmpeg` for mp4) |
| Enable crop | `--crop` |
| Background color | `-bg / --bg_color_hex` |

Changing model / device / float32 / buffer count requires re-Opening the video
(the panel tells you when that's needed).

## Video Segmentation tab (Task 2)

Switch to the **Video Segmentation** tab (top of the page). It has two parts:
a **New segmentation task** form (left) and a **Task queue** (right).

### Submitting a task

Pick a **Task type**:

- **Specific videos** — pick one or more specific video files; each selected
  video becomes its own job (several are grouped as one batch). Use **Browse**
  to pick the prompt file(s) and the videos. In the video browser: single
  click selects, **Shift+click** selects a contiguous range, and
  **⌘/Ctrl+click** toggles additional non-contiguous files. Selected videos
  appear one per row (each with a ✕ to remove it); **+ Add video** adds an
  empty row for manual entry. Equivalent to running
  `python load_prompts_run_video.py --prompt_path <pt> --input_video <video>`
  once per selected video.
- **Video folder** — equivalent to
  `python load_prompts_run_dir.py --prompt_path <pt> --input_dir <dir>`.
  Use **Browse** to pick the **Prompt file (.pt)** and the **Videos folder**.
  The folder's top-level `*.mp4` files are each queued as their own job (same
  as the script, which runs the per-video script on each clip).

**Multiple prompt files**: attach more .pt files (e.g. the same object
authored from different videos) via the per-row **Browse** or **+ Add
another .pt**. The prompt browser supports single click, **Shift+click**
(contiguous range) and **⌘/Ctrl+click** (toggle); the first selected file
fills the row you browsed from and the rest are inserted as new rows after it
(duplicates skipped). All listed files must describe the same object(s);
their exemplar banks are merged into one bank before segmentation (each
file's stale prevframe history is dropped, and the merged bank is capped at
the 32 prompt-memory limit). The task bar then shows a `N × .pt merged` chip.

The **Settings** dropdown exposes the relevant `load_prompts_run_video.py`
parameters: model path, device, base size, num buffers, background color,
ffmpeg path, aspect-ratio / float32, and the `--pure_text` mode (runs each
saved text prompt on every frame, SAM3 only) with its score threshold.

### Queue & progress

Submitted jobs run **one at a time, in order**, on a background worker thread.
The queue lists every job with:

- a status pill (`queued` / `loading` / `running` / `saving` / `done` /
  `error` / `cancelled`),
- a live progress bar + `frame N/total`,
- an estimated remaining time while running (`~Xm Ys left`), computed from
  the frame-processing rate (model/prompt loading time is excluded),
- the saved result path(s) once done, or the error message on failure.

Folder batches are grouped under a header showing the folder name and clip
count, so each clip's progress is individually visible. **Cancel** works on
queued jobs (dropped) and running jobs (finishes the current frame, then stops
without saving). **Clear all** removes completed/failed/cancelled jobs from
the list **and** wipes all generated segmentation artifacts - the Python
equivalent of the repo-root `clear_all.sh`: `./saved_images/run_video/`,
`./generated_mask_videos/`, and every `./videos/<group>/<name>/` frame folder
that has a sibling `./videos/<group>/<name>.mp4` (source videos are kept).

Finished jobs **persist across server restarts** — they are written to
`webui/seg_job_history.json` and restored on startup (jobs that were still
queued/running when the server stopped are shown as cancelled with a note).
They are removed only by **Clear all**.

### Preview / Repair / Accept / Delete (finished jobs)

Each finished job card has three buttons on the bottom right:

- **Preview** — generates the mask preview video (the `check_generated_masks.py`
  flow: extract the job's tar files, merge multiple object masks into rgba
  png frames, encode a white-background mp4). The frames are kept in
  `./generated_mask_videos/.jobs/<video_name>_<artifact_id>/frames/` until
  Accept, and the video is `preview.mp4` in the same job directory.
  The video name excludes the file extension. At startup the server renames
  existing job directories that used only the artifact ID. While
  generating, the button shows a circular progress ring; when done it becomes
  a play button, and pressing it again opens a video dialog (seekable
  progress bar, X in the top-right corner; the video just stops when finished,
  the window stays open). Requires `imageio` + `imageio-ffmpeg` (same as
  `util/multithread_video_writer.py`).
  Open **Preview** to regenerate previews created before job-specific
  storage. Regeneration uses the existing result tars and accepted repairs,
  and recreates pending repair clips from their staged frames.
  For jobs with Exclude buffers, Preview and Repair clear any pixel covered
  by an Exclude mask after compositing the Include masks. The job saves
  per-object PNG tars with transparent backgrounds so the masks are available
  for compositing. Existing prompt files without Exclude metadata keep their
  original behavior. When merging prompt files, a shared buffer index must
  have the same role in each file that uses it.
- **Repair** — for isolated flawed frames (the mask breaks on a frame or
  short range, then tracking recovers). Opens the preview video with an
  **A/D point picker**: play or scrub to the start of a flawed range and
  press **Set A** (keyboard `A`), then press **Set D** (keyboard `D`) at the
  end of the range — once
  both points are set the range is committed as a **clip** (shown as a chip
  under the picker and as a marked range on the repair timeline). While the
  picker is open, use `←` / `→` to pause and move exactly one frame at a
  time. Press `A` again to cancel the draft A marker; press `S` to create a
  single-frame clip at the current frame. Use the **Playback speed** selector
  to play at ×1, ×0.5, or ×0.25. Click a chip or its timeline range to select and loop that clip;
  click its ✕ to remove it. Repeat Set A / Set D to add more clips — **several
  clips can be selected at once** (they must not overlap or even touch; the
  newest marked clip appears first); each chip has its own direction dropdown and a
  ✕ button to remove it; if the preview is not ready yet it is queued
  automatically. Per clip, pick a direction:
  - **forward** — the mask of the frame right before the range is used as the
    seed; the range is re-tracked forward from it;
  - **backward** — the mask of the frame right after the range is used as the
    seed; the range is re-tracked backward from it.
  A direction that has no seed frame is grayed out: if a clip starts at the
  first frame (0), **forward** is unavailable; if a clip ends at the last
  frame, **backward** is unavailable — the picker switches to the remaining
  direction automatically. Then **Start repair**. The picker reads the
  generated preview PNGs directly (rather than seeking in the preview mp4)
  and retains the current frame plus roughly 30 frames on either side in the
  browser cache. Its progress bar maps 1:1 to 0-based mask frame indices (the
  current frame under the playhead is shown next to the Set A / Set D
  buttons).

  Mechanically each clip seeds a fresh tracking run with
  `initialize_from_mask(encoded_seed_frame, saved_mask)` and steps its range
  with `step_video_masking` (same calls as normal tracking; the saved
  exemplar bank is kept as the prompt memory; the model/banks are loaded once
  for the whole repair). Repaired frames are staged under
  `./generated_mask_videos/.repair_staging/<artifact_id>/clipNN/` and each clip is
  encoded into its own short preview
  `./generated_mask_videos/.jobs/<video_name>_<artifact_id>/repair-NN.mp4` — exactly the
  selected A/D frame range (no context frames); the untouched full video is
  the normal mask preview.
  **The original result files are not touched until you decide**. After the
  tracking pass finishes, the button row shows **one `▶ <range>` button per
  clip**; pressing it plays that clip's preview in the same video dialog,
  which gains an **Accept repair** / **Discard** footer (a clip dropdown
  appears when several clips are pending). **Each clip is decided
  independently**:
  - **Accept repair** (applies that clip's repair in the background —
    overwriting only its generated preview PNG frames; the task's **Preview**
    button changes to **Regenerate**, which rebuilds the full preview mp4 once
    after you have accepted all desired clips; the job can afterwards be
    Accepted to `./videos/` as usual);
  - **Discard** (that clip's staging + preview mp4 are deleted, the original
    frames are kept as-is).
  A green `repaired: …` chip lists the frames already accepted.
  By default the **result tar(s) are left unchanged** (skipping the slow
  multi-GB copy); the footer's "Also update result tar (slow)" checkbox makes
  the apply step re-copy the tar(s) so they contain the repaired frames too.
  When the tar is skipped, the repaired frames are kept as per-job overrides
  and re-applied whenever the preview is regenerated from the tar(s), so the
  preview never regresses to the flawed frames. While applying, the button
  row shows a progress ring (`Applying N%`) for that clip and Accept /
  Discard are unavailable; the ring's tooltip shows the current stage — the
  repaired frames are copied into the preview PNGs; the full preview mp4 is
  rebuilt only when **Regenerate** is pressed (plus the tar re-copy first,
  ~0–50%, when the checkbox is on), with per-stage progress reported
  throughout. If the apply step
  fails, the pending clip is kept (with the error shown) so Accept can be
  retried. The pending/accepted repair state survives server restarts (kept
  in the staging `meta.json`).
  Tracking-mode jobs only (not pure_text), and not available once the mask
  frames have been accepted.
- **Accept** — moves the generated frames to `./videos/<garment>/<video_stem>/`
  (`<garment>` is the video stem without its last `_`-separated part, exactly
  like `check_generated_masks.py`).
- **Delete** — deletes the job's saved result files (tars or mp4), the
  generated frames and the preview mp4. Frames already accepted under
  `./videos/<garment>/<video_stem>/` are kept.

Previews run **one at a time, in a FIFO queue**:
- When a finished job has tar results, its preview is **queued automatically**
  as soon as the job completes (the job message says "Mask preview queued").
  Pressing Preview again is unnecessary (and a no-op while queued/generating).
- Pressing Preview on any finished job while another preview is generating
  adds it to the same queue: the button shows a 0% ring until its turn comes,
  then generation starts automatically (no need to re-press).

Preview/Accept need tar results; jobs saved as mp4 (ffmpeg configured) show
those two buttons disabled.

Results are written to `<repo_root>/saved_images/run_video/<video_stem>/`
(ffmpeg mp4 if an ffmpeg path is set, otherwise a PNG tarfile) — the same
output layout as the script.

### Segmentation API

- `GET  /api/seg/queue` — queue + counts + progress
- `POST /api/seg/submit` — `{kind, prompt_path, prompt_paths?, video_path|video_paths|input_dir, config}`;
  `prompt_paths` is a list of .pt files of the same object whose exemplar
  banks are merged, and `video_paths` is a list of specific video files
  (one job each; legacy single-`prompt_path`/`video_path` still works)
- `POST /api/seg/cancel` — `{job_id}`
- `POST /api/seg/clear` — **Clear all**: remove finished jobs + wipe all
  generated artifacts (clear_all.sh equivalent)
- `POST /api/seg/delete_job` — `{job_id}` remove a cancelled job's bar (also from the persisted history)
- `GET  /api/seg/browse?path=&kind=pt|video|dir` — server path browser
- `POST /api/seg/preview` — `{job_id}` start (or queue) mask preview
  generation; returns `queued: true` when the job waits behind another
  preview
- `GET  /api/seg/preview_video?job_id=` — stream the preview mp4 (Range-aware)
- `GET  /api/seg/repair_frame?job_id=&frame=N` — return preview PNG frame N
  for the Repair picker
- `POST /api/seg/repair` — `{job_id, clips: [{frames, direction:
  forward|backward}, …]}` start a frame repair for one or more clips (runs in
  the background; per-clip previews appear in the job poll)
- `GET  /api/seg/repair_video?job_id=&clip=N` — stream clip N's repair
  preview mp4 (Range-aware)
- `POST /api/seg/repair/accept` — `{job_id, clip: N, rewrite_tar: false}`
  apply clip N's repair: corresponding preview PNG frames always, tar(s) only
  when `rewrite_tar` is true; regenerate the full preview mp4 separately
- `POST /api/seg/repair/accept_all` — `{job_id, rewrite_tar: false}` apply
  all pending repair clips serially; completed clips remain accepted if a
  later clip fails
- `POST /api/seg/repair/discard` — `{job_id, clip: N}` throw away clip N's
  pending repair
- `POST /api/seg/accept` — `{job_id}` move frames to `./videos/<garment>/<name>/`
- `POST /api/seg/delete` — `{job_id}` delete the job's result artifacts

## Files

- `server.py` — stdlib HTTP server; authoring session + background
  segmentation queue (both mirror the reference scripts)
- `static/index.html`, `static/style.css`, `static/app.js` — the web page
- `task.md` — task description
- `seg_job_history.json` — created at runtime; persisted finished
  segmentation jobs (survives restarts, cleared by **Clear all**)

## Notes

- Single-user tool: one shared session, all requests serialized.
- Like the script, the web server keeps `ReversibleLoopingVideoReader` as the
  single source of truth for playback (forward/reverse/looping).
- Mask previews are encoded with `imageio` + `imageio-ffmpeg` (the same
  dependency `util/multithread_video_writer.py` / `check_generated_masks.py`
  use); the Preview and Repair actions need it.
- Per the task, this was developed only — it has not been run/tested on this
  machine.
