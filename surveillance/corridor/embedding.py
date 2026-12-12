"""One appearance vector, a colour name and two thumbnails per vehicle track (GPU stage, after the harvest).

Input: the crops the corridor consumer kept (<cache>/corridor/crops/, at most 6 per track, clearest first).
The vector comes from a vehicle ReID network with the ResNet50-IBN-a layout of surveillance/reid_backbone.py (2048
numbers, the crop and its mirror image added, as in training), run on every kept crop; the track's vector is the
quality-weighted mean of its crops' vectors, L2-normalised. Averaging several views of one vehicle is the usual way to
make a track vector steadier than any single crop. Which network (`weights`):

    veriwild  fast-reid's VERI-Wild model (BoT, R50-IBN-a, GeM pooling, 256 px), converted to the team's format by
              `tools/reid_lab.py convert-fastreid`. Measured better than the team's on this road, inside the full
              matcher (docs/REID_DHAKA.md). Its training data (VERI-Wild) is licensed for research only.
    team      the team's network (CityFlowV2 + VehicleX, 320 px), models/reid/.

The model's name is stored in reid.npz (`model`): the duplicate / fragment limits in trajectories.py depend on it,
because cosines are not on the same scale across networks.

Writes <cache>/corridor/:
    reid.npz          tids (int32), vecs (float16, n x 2048, unit length), n_crops (int16), model ("veriwild"/"team")
    track_info.json   {tid: {"colour", "colour_share", "n_crops", "thumbs": [file, ...], "crop_frames": [...]}}
    thumbs/<tid>_<k>.jpg  the K best crops, long side THUMB_SIDE (for the viewer and the by-eye check page)
"""

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

TOP_N = 6
THUMBS = 2
THUMB_SIDE = 256


def model_name(weights_file):
    return "veriwild" if "veriwild" in Path(weights_file).name.lower() else "team"


def _model(device, weights=None):
    import torch
    from surveillance import reid_backbone as RB
    from surveillance.embed import weights_path
    w = Path(weights) if weights else weights_path()
    if w is None or not Path(w).is_file():
        raise FileNotFoundError(f"no ReID weights at {w} (team: models/reid/reid_resnet50_ibn_a_320_syn_exclS02.pth; "
                                "VERI-Wild: tools/reid_lab.py convert-fastreid)")
    model = RB.load(w).to(device).eval()
    model = model.to(memory_format=torch.channels_last)
    return model, Path(w).name


def _embed(model, crops, device, batch=64):
    import torch
    import torch.nn.functional as F
    from surveillance import reid_backbone as RB
    out = []
    with torch.inference_mode():
        for i in range(0, len(crops), batch):
            # each network at the input size it was trained at (team 320 px, VERI-Wild 256 px; stored in the file)
            x = torch.from_numpy(RB.prepare(crops[i:i + batch], getattr(model, "size", RB.SIZE))).to(device)
            x = x.contiguous(memory_format=torch.channels_last)
            f = model(x)
            f = F.normalize(f + model(torch.flip(x, dims=[3])), dim=1)
            out.append(f.float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, RB.EMBED_DIM), np.float32)


def run(cache_dir, device=None, batch=64, weights=None, log=print):
    import torch
    from surveillance.passed import name_colour
    t0 = time.time()
    d = Path(cache_dir) / "corridor"
    idx = d / "crops" / "index.jsonl"
    if not idx.exists():
        raise FileNotFoundError(f"{idx}: run the harvest with the corridor consumer first")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True        # one fixed input size per network: let cuDNN pick the fastest kernels
    model, wname = _model(device, weights)
    by = defaultdict(list)
    for line in open(idx):
        r = json.loads(line)
        by[r["tid"]].append(r)
    (d / "thumbs").mkdir(exist_ok=True)
    tids = sorted(by)
    vecs = np.zeros((len(tids), 2048), np.float16)
    ncrops = np.zeros(len(tids), np.int16)
    info = {}
    pending, owners = [], []          # crops of several tracks go through the network together

    def flush():
        if not pending:
            return
        v = _embed(model, [p[0] for p in pending], device, batch)
        groups = defaultdict(list)
        for (crop, wgt), (i, _tid), vec in zip(pending, owners, v):
            groups[i].append((wgt, vec))
        for i, lst in groups.items():
            w = np.array([g[0] for g in lst], np.float32)
            m = (np.stack([g[1] for g in lst]) * w[:, None]).sum(0)
            vecs[i] = (m / max(1e-9, np.linalg.norm(m))).astype(np.float16)
        pending.clear()
        owners.clear()

    # the crops sit in thousands of small files (slow one by one on the team laptop's NTFS drive): read them with a
    # pool of threads, a block of tracks at a time so memory stays bounded
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=8)
    chosen = {tid: sorted(by[tid], key=lambda r: -r["score"])[:TOP_N] for tid in tids}
    loaded = {}

    def preload(block):
        files = [(tid, k, r) for tid in block for k, r in enumerate(chosen[tid])]
        imgs = pool.map(lambda x: cv2.imread(str(d / "crops" / x[2]["file"])), files)
        for (tid, k, r), img in zip(files, imgs):
            loaded[(tid, k)] = img

    BLOCK = 256
    for i, tid in enumerate(tids):
        if i % BLOCK == 0:
            loaded.clear()
            preload(tids[i:i + BLOCK])
        rows = chosen[tid]
        crops, used = [], []
        for k, r in enumerate(rows):
            img = loaded.get((tid, k))
            if img is not None:
                crops.append(img)
                used.append(r)
        if not crops:
            continue
        ncrops[i] = len(crops)
        for img, r in zip(crops, used):
            # sharper and bigger views count more; never zero
            pending.append((img, max(1.0, r["score"]) * (0.5 + min(1.0, r.get("sharp", 0) / 300.0))))
            owners.append((i, tid))
        names = Counter()
        shares = defaultdict(list)
        for img in crops[:3]:
            name, share = name_colour(img)
            names[name] += 1
            shares[name].append(share)
        colour = names.most_common(1)[0][0]
        thumbs = []
        for k, img in enumerate(crops[:THUMBS]):
            s = min(1.0, THUMB_SIDE / float(max(img.shape[:2])))
            t = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                           interpolation=cv2.INTER_AREA) if s < 1 else img
            fn = f"{tid}_{k}.jpg"
            cv2.imwrite(str(d / "thumbs" / fn), t, [cv2.IMWRITE_JPEG_QUALITY, 88])
            thumbs.append(fn)
        info[str(tid)] = {"colour": colour, "colour_share": round(float(np.mean(shares[colour])), 3),
                          "n_crops": len(crops), "thumbs": thumbs, "crop_frames": [r["f"] for r in used]}
        if len(pending) >= 8 * batch:
            flush()
    flush()
    pool.shutdown()
    np.savez_compressed(d / "reid.npz", tids=np.array(tids, np.int32), vecs=vecs, n_crops=ncrops,
                        model=np.array(model_name(wname)))
    (d / "track_info.json").write_text(json.dumps(info, separators=(",", ":")) + "\n")
    summary = {"tracks": len(tids), "with_vector": int((ncrops > 0).sum()), "device": device, "weights": wname,
               "model": model_name(wname),
               "seconds": round(time.time() - t0, 1)}
    (d / "embed.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(f"[corridor embed] {summary}")
    return summary
