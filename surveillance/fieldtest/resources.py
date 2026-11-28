"""How many CPUs this process may really use, and thread caps derived from it.

On a rented pod the container reports every core of the host (os.cpu_count() = 128, sched_getaffinity = 128) while a cgroup
quota lets it use ~13.6 of them. Libraries that size their thread pools from the visible core count (torch/OpenMP, ffmpeg's
filter graph, OpenCV) then run 128 threads on 13 cores, and the time goes into context switches and page faults (sys
time was larger than user time in the first pod measurements). Everything here reads the quota instead.
"""

import os
import sys
from pathlib import Path


def _cgroup_cores():
    """CPU limit of the cgroup as a float number of cores, or None if unlimited / unknown (v2, then v1)."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            return int(quota) / int(period)
        return None
    except (OSError, ValueError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        return quota / period if quota > 0 and period > 0 else None
    except (OSError, ValueError):
        return None


def cpu_allowance():
    """Whole CPUs this process can use: min(affinity mask, cgroup quota rounded), at least 1.
    FIELDTEST_CPUS overrides it (for testing a slice of a bigger machine)."""
    forced = os.environ.get("FIELDTEST_CPUS", "")
    if forced.isdigit() and int(forced) > 0:
        return int(forced)
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:               # macOS
        n = os.cpu_count() or 1
    cores = _cgroup_cores()
    if cores:
        n = min(n, max(1, int(cores + 0.5)))
    return max(1, n)


def set_thread_env():
    """Cap the pools that read environment variables when they load (OpenMP, MKL, OpenBLAS: torch, numpy). Call before
    torch is imported. Never overrides a value the user set."""
    n = str(cpu_allowance())
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, n)


def apply_thread_caps(on_gpu, log=print):
    """Cap torch and OpenCV in this process. With the model on a GPU the CPU only prepares and tracks, so torch gets 4
    threads; on the CPU it gets everything allowed. OpenCV (resize) gets up to 8: more does not speed up a 1600 px resize.
    ffmpeg is sized by the reader (ffmpeg_threads). Returns the numbers used, e.g. {"cpus": 14, "torch": 4, "cv2": 8}."""
    import cv2
    n = cpu_allowance()
    caps = {"cpus": n, "torch": n if not on_gpu else min(n, 4), "cv2": min(n, 8)}
    cv2.setNumThreads(caps["cv2"])
    torch = sys.modules.get("torch")          # only if something already loaded it: importing it costs seconds
    if torch is not None:
        torch.set_num_threads(caps["torch"])
    log(f"threads: {caps['cpus']} CPUs allowed -> torch {caps['torch']}, opencv {caps['cv2']}, "
        f"ffmpeg {ffmpeg_threads(True)} (GPU decode) / {ffmpeg_threads(False)} (software decode)")
    return caps


def ffmpeg_threads(hardware_decode):
    """ffmpeg -threads / -filter_threads: with NVDEC only the colour conversion runs on the CPU (a few threads are
    enough), the software decoder wants everything it is allowed (capped at 16: every frame thread holds an 8K frame)."""
    n = cpu_allowance()
    return min(n, 6) if hardware_decode else min(n, 16)
