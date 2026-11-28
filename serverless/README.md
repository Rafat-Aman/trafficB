# Runpod Serverless worker

The GPU side of the analysis service (contract: `docs/fieldtest/GPU_SERVICE.md`). A queue endpoint runs one job per
uploaded video: it fetches the code + models and the video over signed links from the site, runs the field-test
pipeline, and PUTs a results tar back. No Runpod storage is used; the worker's disk vanishes with it.

## Endpoint settings

| Setting | Value |
|---|---|
| Image | `runpod/pytorch:2.1.0-cu1281-torch280-ubuntu2404` (torch and CUDA are inside) |
| Container start command | `bash -c "curl -fsSL --retry 5 https://trafficbd.me/worker/start.sh -o /tmp/worker_start.sh && bash /tmp/worker_start.sh"` (not `/start.sh`: the image has its own; the script does not depend on where it sits) |
| Container disk | 60 GB (video up to ~15 GB, a converted copy if the file needs it, results, bundle, packages) |
| Network volume | none |
| GPU | 16 GB cards first (RTX A4000/A4500 class): the 8K pod runs used about 2 GB of VRAM |
| Workers | max 1 while testing; the site sends at most one job at a time |
| Execution timeout | set per job by the site (`GPU_JOB_TIMEOUT_MIN`); the site also sends `opts.time_budget_s` (timeout minus 120 s) |
| Environment | none needed. Optional: `SITE_BASE_URL` (default `https://trafficbd.me`), `WORKER_HOME` (default `/root/worker`) |

## Files

| File | What it is |
|---|---|
| `start.sh` | Boot: installs ffmpeg and the pip list if missing (idempotent), fetches `handler.py` from the site, runs it. The pip list is inline because the bundle only arrives with a job; `requirements.txt` mirrors it (a test keeps them equal). |
| `handler.py` | The Runpod handler: validate, fetch + verify + unpack the bundle (cached per SHA-256), stream the video (retries, Range resume), run `run_pipeline.py` and relay `@@progress` lines to `progress_update`, pack and PUT the results, clean up. Standard library only besides `runpod`. |
| `run_pipeline.py` | Runs inside the bundle: probe, decode check (convert to H.264 once if the reader cannot decode), detector size and thread choice, harvest and every stage, `run/worker.json`. |
| `bundle_manifest.txt` | One repo-relative path or glob per line (no comment lines, so a simple parser cannot trip): what the site puts in the bundle. A test walks the imports of `tools/field_test.py` and every fieldtest module and fails when one is missing here. |
| `requirements.txt` | The pip list, pinned as in `tools/pod_setup.sh`. |

## Job flow and results

Input and output are exactly section 5 of the contract. Progress text is `<stage> <pct>%` (`bundle`, `video`, `probe`,
`convert`, `harvest`, each stage, `upload`). The results tar is a plain (uncompressed) tar with the top folder `run/`:
everything the cache holds except `helmet/crops/`, `plates/samples/`, `plates/sheets/`, `background/samples/`,
`indicators/part_*.npz`, `render/annotated.mp4`, and `tracks.jsonl` above 200 MB. `run/worker.json` is the same dict as
the returned `worker`; `run/worker.log` is the last megabyte of the pipeline log with every URL query string hidden.

Pipeline settings are the same for every video (as in `tools/pod_job_videos.sh`). The only input-dependent choices are the
detector size (long side >= 7000 px: 2560, >= 3800: 1920, else 1280) and the thread count (the CPU quota from
`RUNPOD_CPU_COUNT`, else the cgroup limit). The roadrules stage runs with `vlm=off`, and no pipeline process gets any
variable whose name contains KEY, SECRET, TOKEN or PASSWORD.

Video sources: `video.url` (signed link, streamed with Range resume) or `video.drive_id` (the worker runs gdown, 3 tries with
backoff; Drive's daily quota and a file not shared as "Anyone with the link" are handled failures with a plain reason;
`worker.drive_file` records Drive's file name and size). `opts.trim = {start_s, duration_s}` (0 or more, 5 to 3600 s)
cuts that slice right after the download with ffmpeg stream copy, deletes the full file, and records it in `worker.trim`;
a start past the end of the video is a handled failure.

Time budget: with `opts.time_budget_s` the pipeline starts no new stage after 80 % of what is left once the downloads are
done, kills a child still running at 97 %, lists what it left out in `worker.skipped`, and the handler always packs and
uploads what exists. Skipped render/report after a finished rules stage is still `ok` (see the warning); a skipped rules
stage is a failure.

Failures: a bad input, an expired link, a checksum mismatch, a video that is too short or unreadable, or no GPU give
`{"ok": false, "failure": "<short reason>", "worker": {...}}`. The key is `failure`, never `error`: Runpod cuts an output
with an `error` key down to that text and marks the job FAILED, losing `worker`. Only a bug in the handler is raised, so a
Runpod FAILED status means the handler crashed. Once the pipeline has produced anything, whatever exists is
uploaded even when the job fails. A failed stage other than harvest and rules is only a warning in `worker.warnings`.

## Tests

    .venv/bin/python -m unittest tests.test_serverless_worker -v

The `runpod` package is not needed for them.
