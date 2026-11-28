#!/usr/bin/env python3
"""Run the field-test pipeline on ONE video, on a GPU worker. Started by serverless/handler.py inside the unpacked bundle.

    python serverless/run_pipeline.py --repo DIR --video FILE --out DIR [--opts-json '{"helmet": false}']

What it does, in order (the same commands as tools/pod_job_videos.sh, no per-video tuning):
  1. probe the input with ffprobe: no video stream / unreadable / shorter than 3 s is a clear, short error. Codec, size,
     fps, duration, rotation, bit depth and "variable frame rate" are recorded.
  2. decode a few frames with the pipeline's own reader (surveillance/fieldtest/video.py). If that fails, convert the
     video ONCE to H.264 with the software encoder (same resolution) and use the copy.
  3. pick the detector input size from the frame size (long side >= 7000 px: 2560, >= 3800: 1920, else 1280) and the thread
     count from the CPU quota the container may really use.
  4. harvest, then the stages background, roadmarks, roadrules, plates, indicators, [helmet], rules, render, report.
     A stage that fails is recorded and the rest still run. A failed harvest skips everything except the report.
  5. write <out>/run/worker.json: GPU, CPUs, decoder and measured fps, input probe, per-stage seconds and exit codes,
     warnings. The handler adds its own numbers and packs <out>/run/ for upload.

Output protocol: every line goes to stdout; lines starting with "@@progress " carry "<stage> <pct>%" for the handler, which
passes them to Runpod. Exit code 0 = usable result (harvest done and the rules stage wrote rules/events.json), 1 = failed
(the reason is "failure" in worker.json), 2 = bad arguments. The roadrules stage runs with its VLM off and the child
processes get no API keys: the worker holds none.

TIME BUDGET. opts.time_budget_s is the time this script has in total (the handler subtracts what the downloads took). No new
stage starts after 80 % of it (the stages left are listed in worker.json "skipped" and as warnings), and a child still
running at 97 % is killed (exit 124), so the handler always has time to pack and upload what exists.

The two functions that touch the outside world are module-level on purpose, so tests can replace them:
run_cmd (runs one child process) and decode_check (opens the video with the pipeline's reader).
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

MIN_SECONDS = 3.0                    # shorter clips have no usable traffic scene
MODEL = "bd_vehicles_best.pt"
OCR = "surveillance.fieldtest.ocr_v4:PlateOCRv4"
# Stage order of tools/pod_job_videos.sh; helmet is added before rules only when the job asks for it.
STAGES_BEFORE_RULES = ("background", "roadmarks", "roadrules", "plates", "indicators")
STAGES_AFTER_RULES = ("rules", "render", "report")
EXTRA_STAGE_OPTS = {"roadrules": ["vlm=off"],          # no keys on the worker: never call a VLM
                    "render": ["only=events"]}         # stills + short clips, no 1 GB annotated video
SOFT_FRACTION = 0.80                 # no new stage after this share of the time budget
HARD_FRACTION = 0.97                 # a running child is killed at this share
SECRET_ENV = re.compile(r"(API_KEY|SECRET|TOKEN|PASSWORD|DASHSCOPE|QWEN)", re.I)


class PipelineError(Exception):
    """A failure with a short, human-readable message (it ends up in the job's "failure")."""

    def __init__(self, message, probe=None):
        super().__init__(message)
        self.probe = probe or {}


def say(msg):
    print(msg, flush=True)


def progress(text):
    """Tell the handler where we are: shows up in Runpod's /status as `<stage> <pct>%`."""
    say(f"@@progress {text}")


# ------------------------------------------------------------------------------------------------ input probe

def _fraction(text):
    """'30000/1001' -> 29.97; anything unusable -> 0.0."""
    try:
        v = float(Fraction(str(text)))
        return v if v > 0 else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def _bit_depth(stream):
    raw = str(stream.get("bits_per_raw_sample") or "")
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    m = re.search(r"p(9|10|12|14|16)(le|be)?$", str(stream.get("pix_fmt") or ""))
    return int(m.group(1)) if m else 8


def _rotation(stream):
    """Clockwise degrees that turn the stored picture upright (same rule as surveillance/fieldtest/video.py)."""
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:                       # display matrix: counter-clockwise degrees, so negate
            return int(round(-float(sd["rotation"]))) % 360
    try:
        return int(round(float((stream.get("tags") or {}).get("rotate", 0)))) % 360
    except ValueError:
        return 0


def probe_video(path):
    """Describe the video's first picture stream. Raises PipelineError with a short reason when it cannot be used.
    Returns {"codec", "profile", "pix_fmt", "bit_depth", "w", "h" (as stored), "display_w", "display_h", "fps" (average),
    "r_fps", "vfr", "duration", "nb_frames", "rotation", "bit_rate", "container", "bytes"}."""
    path = str(path)
    if not shutil.which("ffprobe"):
        raise PipelineError("ffprobe is not installed on the worker")
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                           capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        raise PipelineError("the video file could not be read (ffprobe timed out)")
    try:
        info = json.loads(r.stdout or "{}")
    except ValueError:
        info = {}
    if r.returncode != 0 or not info.get("streams") and not info.get("format"):
        why = (r.stderr.strip().splitlines() or ["unknown error"])[-1]
        raise PipelineError(f"the file is not a readable video ({why[:120]})")
    videos = [s for s in info.get("streams", []) if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")]
    if not videos:
        raise PipelineError("the file has no video stream")
    s = videos[0]
    fmt = info.get("format") or {}
    w, h = int(s.get("width") or 0), int(s.get("height") or 0)
    rot = _rotation(s)
    avg, rfr = _fraction(s.get("avg_frame_rate")), _fraction(s.get("r_frame_rate"))
    fps = avg or rfr
    nb = int(s["nb_frames"]) if str(s.get("nb_frames", "")).isdigit() else 0
    dur = 0.0
    for v in (s.get("duration"), fmt.get("duration")):
        try:
            dur = max(dur, float(v))
        except (TypeError, ValueError):
            pass
    if not dur and nb and fps:
        dur = nb / fps
    probe = {"codec": s.get("codec_name", "?"), "profile": s.get("profile", ""), "pix_fmt": s.get("pix_fmt", ""),
             "bit_depth": _bit_depth(s), "w": w, "h": h,
             "display_w": h if rot in (90, 270) else w, "display_h": w if rot in (90, 270) else h,
             "fps": round(fps, 3), "r_fps": round(rfr, 3),
             # a variable-rate file has an average rate that differs from its "real base" rate
             "vfr": bool(avg and rfr and abs(avg - rfr) / max(avg, rfr) > 0.02),
             "duration": round(dur, 2), "nb_frames": nb, "rotation": rot,
             "bit_rate": int(fmt["bit_rate"]) if str(fmt.get("bit_rate", "")).isdigit() else 0,
             "container": fmt.get("format_name", ""),
             "bytes": int(fmt["size"]) if str(fmt.get("size", "")).isdigit() else os.path.getsize(path)}
    if w <= 0 or h <= 0:
        raise PipelineError("the video has no picture size", probe)
    if dur < MIN_SECONDS:
        raise PipelineError(f"the video is only {dur:.1f} s long (at least {MIN_SECONDS:.0f} s are needed)", probe)
    return probe


# ------------------------------------------------------------------------------------------------ resources

def cpu_quota():
    """CPUs this container may really use. Runpod states it in RUNPOD_CPU_COUNT (the container sees every host core and
    shows no cgroup limit there); else the cgroup quota; else the visible cores. Same order as tools/pod_job_videos.sh."""
    forced = os.environ.get("RUNPOD_CPU_COUNT", "")
    if forced.isdigit() and int(forced) > 0:
        return int(forced)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max" and int(period) > 0 and int(quota) / int(period) >= 1:
            return int(int(quota) / int(period))
    except (OSError, ValueError):
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def choose_imgsz(width, height):
    """Detector input size from the frame size: far vehicles vanish when an 8K frame is shrunk to 960-1280."""
    long_side = max(int(width or 0), int(height or 0))
    if long_side >= 7000 or long_side == 0:
        return 2560
    return 1920 if long_side >= 3800 else 1280


def gpu_info():
    """'NVIDIA A40, 46068 MiB' from nvidia-smi, or '' when there is no usable GPU."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def library_versions():
    """Versions and execution providers, from a child process so a broken install cannot hurt this script."""
    code = ("import json\nd={}\n"
            "for m in ('torch','ultralytics','onnxruntime','cv2'):\n"
            "    try:\n        x=__import__(m); d[m]=getattr(x,'__version__','?')\n"
            "    except Exception as e: d[m]='missing: '+type(e).__name__\n"
            "try:\n    import onnxruntime as o; d['ort_providers']=o.get_available_providers()\n"
            "except Exception: pass\n"
            "try:\n    import torch; d['cuda']=bool(torch.cuda.is_available())\n"
            "except Exception: pass\nprint(json.dumps(d))")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return {}


def child_env(threads, quota):
    """Environment for every child: thread pools sized to the quota, no secrets, unbuffered output."""
    env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = str(threads)
    env["FIELDTEST_CPUS"] = str(quota)          # surveillance/fieldtest/resources.py reads this instead of the host's cores
    env["PYTHONUNBUFFERED"] = "1"
    return env


# ------------------------------------------------------------------------------------------------ child processes

def run_cmd(cmd, cwd, env, on_line=None, timeout=None):
    """Run one child process, hand every output line to on_line, return its exit code. With `timeout` (seconds) the whole
    process group is killed when it runs out and 124 is returned. (Replaced by tests.)"""
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, errors="replace", start_new_session=True)
    timed_out = []

    def kill():
        timed_out.append(True)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass

    timer = None
    if timeout is not None:
        timer = threading.Timer(max(float(timeout), 0.0), kill)
        timer.daemon = True
        timer.start()
    for line in proc.stdout:
        line = line.rstrip("\n")
        if on_line:
            on_line(line)
    proc.stdout.close()
    rc = proc.wait()
    if timer:
        timer.cancel()
    return 124 if timed_out else rc


DECODE_SNIPPET = r'''
import json, sys, time
sys.path.insert(0, sys.argv[1])
try:
    from surveillance.fieldtest.video import VideoReader
except Exception as e:
    print("RESULT " + json.dumps({"ok": False, "kind": "env", "error": type(e).__name__ + ": " + str(e)})); sys.exit(0)
try:
    r = VideoReader(sys.argv[2])
    it = r.frames(0, None, 1, reuse=True)
    n, t0, bad = 0, None, ""
    for f, t, frame in it:
        n += 1
        if frame.shape[:2] != (r.height, r.width):
            bad = "frame size %s differs from %dx%d" % (frame.shape[:2], r.width, r.height); break
        if n == 1:
            t0 = time.perf_counter()
        if n >= int(sys.argv[3]):
            break
    dt = time.perf_counter() - t0 if t0 else 0.0
    it.close()
    out = {"ok": n > 0 and not bad, "kind": "decode", "error": bad or ("no frame could be decoded" if n == 0 else ""),
           "decoder": r.decoder, "decoder_log": r.decoder_log, "frames": n, "w": r.width, "h": r.height,
           "fps": r.fps, "rotation": r.rotation, "n_frames": r.n_frames, "seek_exact": r.seek_exact,
           "decode_fps": round((n - 1) / dt, 2) if n > 1 and dt > 0 else 0.0}
    r.close()
except Exception as e:
    out = {"ok": False, "kind": "decode", "error": type(e).__name__ + ": " + str(e)}
print("RESULT " + json.dumps(out))
'''


def decode_check(repo, video, n_frames=30, timeout=300):
    """Open the video with the pipeline's own reader and decode a few frames. Returns a dict with "ok", "decoder",
    "decode_fps" ...; ok False with kind "env" means the Python environment is broken, kind "decode" means the VIDEO is
    the problem. (Replaced by tests.)"""
    try:
        r = subprocess.run([sys.executable, "-c", DECODE_SNIPPET, str(repo), str(video), str(n_frames)], cwd=str(repo),
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "kind": "decode", "error": f"decoding did not finish in {timeout} s"}
    for line in reversed((r.stdout or "").splitlines()):
        if line.startswith("RESULT "):
            try:
                return json.loads(line[7:])
            except ValueError:
                break
    tail = (r.stderr.strip().splitlines() or ["no output"])[-1][:160]
    return {"ok": False, "kind": "decode", "error": f"reader crashed (exit {r.returncode}): {tail}"}


def _ffmpeg_passthrough_flags():
    """Keep every frame with its own timestamp: -fps_mode passthrough (ffmpeg >= 5.1) or the older -vsync 0."""
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"], capture_output=True, text=True, timeout=60)
        return ["-fps_mode", "passthrough"] if "-fps_mode" in r.stdout else ["-vsync", "0"]
    except (OSError, subprocess.TimeoutExpired):
        return ["-vsync", "0"]


def transcode_h264(src, dst, threads, probe, timeout=None):
    """One software H.264 re-encode at the SAME resolution (ffmpeg turns a rotated picture upright by itself and drops the
    tag, so the copy reads as rotation 0). Raises PipelineError when ffmpeg fails."""
    big = max(probe.get("w", 0), probe.get("h", 0)) >= 3800
    cmd = (["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-map", "0:v:0", "-an", "-sn", "-dn"]
           + _ffmpeg_passthrough_flags()
           + ["-c:v", "libx264", "-preset", "ultrafast" if big else "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
              "-threads", str(threads), "-movflags", "+faststart", str(dst)])
    lines = []
    rc = run_cmd(cmd, None, None, lines.append, timeout)
    if rc == 124:
        raise PipelineError("the video conversion to H.264 did not finish within the time budget")
    if rc != 0 or not Path(dst).is_file() or Path(dst).stat().st_size == 0:
        raise PipelineError(f"the video could not be converted to H.264 (ffmpeg exit {rc}: "
                            f"{(lines[-1] if lines else 'no message')[:120]})")


# ------------------------------------------------------------------------------------------------ the run

def _write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def stage_plan(helmet):
    return list(STAGES_BEFORE_RULES) + (["helmet"] if helmet else []) + list(STAGES_AFTER_RULES)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the field-test pipeline on one video (GPU worker).")
    ap.add_argument("--repo", required=True, help="the unpacked bundle: contains tools/field_test.py and the models")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True, help="work folder; the cache goes to <out>/run")
    ap.add_argument("--opts-json", default="{}", help='job options, e.g. {"rules": ["V4"], "helmet": false}')
    ap.add_argument("--transcode", choices=("auto", "force", "never"), default="auto",
                    help="convert to H.264 first: only when the reader cannot decode (auto), always, or never")
    ap.add_argument("--allow-cpu", action="store_true", help="run without a GPU (tests only; the real worker fails fast)")
    a = ap.parse_args(argv)
    try:
        opts = json.loads(a.opts_json)
        assert isinstance(opts, dict)
    except (ValueError, AssertionError):
        say("--opts-json is not a JSON object")
        return 2
    repo, video, out = Path(a.repo).resolve(), Path(a.video).resolve(), Path(a.out).resolve()
    cache = out / "run"
    cache.mkdir(parents=True, exist_ok=True)
    helmet = bool(opts.get("helmet"))
    quota = cpu_quota()
    threads = max(2, quota)                       # one video at a time: it gets every thread the quota allows
    worker = {"started": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC", "cpu_count": os.cpu_count(),
              "cpu_quota": quota, "threads": threads, "stages": {}, "warnings": [], "helmet": helmet,
              "rules_requested": opts.get("rules")}
    t_start = time.time()
    budget = opts.get("time_budget_s")
    budget = float(budget) if isinstance(budget, (int, float)) and not isinstance(budget, bool) and budget > 0 else 0.0
    worker.update(time_budget_s=budget or None, skipped=[])

    def elapsed():
        return time.time() - t_start

    def left():
        """Seconds until children are killed, or None without a budget."""
        return max(0.0, budget * HARD_FRACTION - elapsed()) if budget else None

    def over_soft():
        return bool(budget) and elapsed() > budget * SOFT_FRACTION

    def save():
        worker["seconds"] = round(time.time() - t_start, 1)
        _write_json(cache / "worker.json", worker)

    def fail(message):
        worker.update(ok=False, failure=message)
        save()
        say(f"FAILED: {message}")
        return 1

    # ---- 1. look at the input
    progress("probe 0%")
    try:
        probe = probe_video(video)
    except PipelineError as e:
        worker["input"] = e.probe
        return fail(str(e))
    worker["input"] = probe
    say(f"input: {probe['codec']} {probe['w']}x{probe['h']} rot {probe['rotation']}, {probe['fps']} fps"
        f"{' (variable rate)' if probe['vfr'] else ''}, {probe['duration']} s, {probe['bit_depth']}-bit")
    if probe["vfr"]:
        worker["warnings"].append("variable frame rate: frame times follow the file's average rate")
    worker["gpu"] = gpu_info()
    worker["versions"] = library_versions()
    if not worker["gpu"] and not a.allow_cpu:
        return fail("no GPU is visible on this worker")
    if "CUDAExecutionProvider" not in worker["versions"].get("ort_providers", ["CUDAExecutionProvider"]):
        worker["warnings"].append("onnxruntime has no CUDA provider: the plate detector runs on the CPU")
    progress("probe 100%")

    # ---- 2. can the pipeline's reader decode it? if not, convert once
    used = video
    dc = decode_check(repo, used) if a.transcode != "force" else {"ok": False, "kind": "decode", "error": "forced"}
    if not dc.get("ok") and dc.get("kind") == "env":
        return fail(f"worker environment is broken: {dc.get('error', '')[:150]}")
    if not dc.get("ok") and a.transcode != "never":
        say(f"reader cannot decode the file ({dc.get('error', '')}): converting to H.264")
        progress("convert 0%")
        t0 = time.time()
        dst = out / "converted.mp4"
        try:
            transcode_h264(video, dst, threads, probe, left())
            used = dst
            conv = probe_video(dst)
        except PipelineError as e:
            return fail(str(e))
        worker["transcoded"] = {"seconds": round(time.time() - t0, 1), "reason": dc.get("error", ""),
                                "from": probe["codec"], "to": "h264", "w": conv["w"], "h": conv["h"]}
        worker["warnings"].append(f"the video was converted to H.264 first ({dc.get('error', '')[:80]})")
        progress("convert 100%")
        dc = decode_check(repo, used)
    if not dc.get("ok"):
        return fail(f"the video cannot be decoded: {dc.get('error', 'unknown')[:150]}")
    worker.update(decoder=dc.get("decoder"), decode_fps=dc.get("decode_fps"), decoder_log=dc.get("decoder_log", []),
                  seek_exact=dc.get("seek_exact"))
    pw, ph = (conv["w"], conv["h"]) if "transcoded" in worker else (probe["w"], probe["h"])
    imgsz = choose_imgsz(pw, ph)
    worker["imgsz"] = imgsz
    say(f"decoder {worker['decoder']} ({worker['decode_fps']} fps), detector size {imgsz}, {threads} threads "
        f"(quota {quota}, {os.cpu_count()} visible cores)")
    save()

    env = child_env(threads, quota)
    field_test = [sys.executable, "-u", "tools/field_test.py"]

    # ---- 3. harvest
    harvest_state = {"pct": -1}

    def on_harvest_line(line):
        say(line)
        m = re.search(r"\[harvest\] \d+/\d+ frames \((\d+)%\)", line)
        if m and int(m.group(1)) != harvest_state["pct"]:
            harvest_state["pct"] = int(m.group(1))
            progress(f"harvest {harvest_state['pct']}%")
        m = re.search(r"harvest done: .*\(([\d.]+) fps\)", line)
        if m:
            worker["harvest_fps"] = float(m.group(1))

    if over_soft():
        worker["skipped"] = ["harvest"] + stage_plan(helmet)
        return fail("the time budget was used up before the analysis could start")
    progress("harvest 0%")
    say("=== stage harvest")
    t0 = time.time()
    rc = run_cmd(field_test + ["harvest", "--video", str(used), "--out", str(cache), "--imgsz", str(imgsz), "--step", "1"],
                 str(repo), env, on_harvest_line, left())
    worker["stages"]["harvest"] = {"seconds": round(time.time() - t0, 1), "exit": rc}
    save()
    harvest_ok = rc == 0
    if harvest_ok:
        progress("harvest 100%")
        try:
            meta = json.loads((cache / "meta.json").read_text())
            worker["decoder"] = meta.get("decoder", worker["decoder"])
            worker["frames"] = meta.get("n_processed")
        except (OSError, ValueError):
            pass
    elif rc == 124:
        worker["warnings"].append("harvest was stopped by the time budget: the cache holds only the frames done so far")
    else:
        worker["warnings"].append(f"harvest failed (exit {rc}): only the report is built from what exists")

    # ---- 4. the stages; after a failed harvest only the report
    plan = stage_plan(helmet) if harvest_ok else ["report"]
    for name in plan:
        if over_soft():                           # out of time: leave this and every later stage, then pack what exists
            worker["skipped"].append(name)
            continue
        say(f"=== stage {name}")
        progress(f"{name} 0%")
        t0 = time.time()
        cmd = field_test + ["stage", name, "--out", str(cache), "--opt", f"video={used}", "--opt", f"ocr={OCR}"]
        for extra in EXTRA_STAGE_OPTS.get(name, []):
            cmd += ["--opt", extra]
        rc = run_cmd(cmd, str(repo), env, say, left())
        worker["stages"][name] = {"seconds": round(time.time() - t0, 1), "exit": rc}
        if rc == 124:
            worker["warnings"].append(f"stage {name} was stopped by the time budget")
        elif rc != 0:
            worker["warnings"].append(f"stage {name} failed (exit {rc})")
        progress(f"{name} 100%")
        save()

    # ---- 5. verdict: harvest done and the rules stage wrote its events
    if worker["skipped"]:
        worker["warnings"].append("skipped for lack of time: " + ", ".join(worker["skipped"]))
        say("skipped for lack of time: " + ", ".join(worker["skipped"]))
    events = cache / "rules" / "events.json"
    if not harvest_ok:
        hx = worker["stages"]["harvest"]["exit"]
        return fail("the time budget ran out during harvest" if hx == 124 else f"harvest failed (exit {hx})")
    rules_exit = worker["stages"].get("rules", {}).get("exit")
    if "rules" in worker["skipped"]:
        return fail("the time budget ran out before the rules stage")
    if rules_exit != 0 or not events.is_file():
        return fail("the time budget ran out during the rules stage" if rules_exit == 124
                    else f"the rules stage failed (exit {rules_exit})")
    worker["ok"] = True
    save()
    say(f"done in {worker['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
