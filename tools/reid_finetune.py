#!/usr/bin/env python3
"""Adapt the team's ReID network (ResNet50-IBN-a, CityFlowV2 + VehicleX) to Dhaka with the corridor's own footage,
no hand labels. PROPOSAL CODE: only `--dry-run` has been run (see docs/REID_DHAKA.md, "Fine-tuning"); a real run
waits for the team's go.

Pseudo-identities (built from the TRAIN half of the timeline only, so the other half stays a clean test):
    1. every vehicle path at one camera is one identity: its crops at different distances and moments are
       positives (the tracker and the duplicate merge already decided they are one vehicle)
    2. paths at two cameras that the matcher links with high confidence (cost below --link-max, plates ON:
       a confident same-six-digit plate forces the link) become ONE identity: these are the cross-camera
       positives the network most needs (new angle, light, background)
    3. every other identity is a negative; vehicles in view at the same moment at one camera are certainly
       different, and the batch sampler puts same-class vehicles together so the negatives are hard
Then, as in unsupervised domain adaptation for ReID (clustering / pseudo-label rounds, e.g. the AI City winners'
test-set adaptation and SpCL / MMT in the Vehicle_reID-Collection list): embed again with the new network,
re-link, rebuild the identities, train another round (--rounds is left to the caller: one call = one round).

Training: identity cross-entropy (label smoothing 0.1) on the BN-neck output + batch-hard triplet (margin 0.3) on
the pooled feature, P identities x K crops per batch, Adam (backbone 3.5e-5, head 3.5e-4), the stem and stage 1
frozen, light augmentation (flip, small crop/scale, colour jitter, random erasing). Same input as inference
(320 px squash, ImageNet normalisation). Saves a checkpoint `reid_backbone.load` accepts, under
dataset11december/corridor/reid_lab/candidates/ (git-ignored; never picked up automatically: the pipeline keeps the
team file until someone swaps it).

    .venv/bin/python tools/reid_finetune.py --dry-run                       # builds the data, 2 tiny CPU steps
    ~/.venvs/dhaka-gpu/bin/python tools/reid_finetune.py --device cuda --epochs 12 --size 256 --batch 32
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LAB = ROOT / "dataset11december" / "corridor" / "reid_lab"
RESULTS = ROOT / "dataset11december" / "corridor" / "results"


def pseudo_ids(cut=None, link_max=-3.0, max_crops=6, half="first"):
    """[(crop file, pid, cam_index)], {pid: [paths' keys]}, the cut time. Only vehicles of the chosen half."""
    from surveillance.corridor import match as MT, reid_lab as L
    cams = L.load_cameras(partial=True)
    if cut is None:
        times = sorted(p["t1"] for ps in cams.values() for p in ps)
        cut = times[len(times) // 2]
    inside = (lambda t: t < cut) if half == "first" else (lambda t: t >= cut)
    # union-find over (cam, index)
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for cam, ps in cams.items():
        for i, p in enumerate(ps):
            if inside(p["t1"]):
                find((cam, i))
    links = MT.link(cams, use_plates=True, log=lambda *x: None)
    n_cross = 0
    for l in links:
        a, b = (l["from"], l["a"]), (l["to"], l["b"])
        if l["cost"] <= link_max and a in parent and b in parent:
            parent[find(a)] = find(b)
            n_cross += 1
    groups = defaultdict(list)
    for x in list(parent):
        groups[find(x)].append(x)
    # crops per path
    idx = {}
    rows = []
    cam_ix = {c: k for k, c in enumerate(L.ORDER)}
    pid_of = {}
    for pid, (root, members) in enumerate(sorted(groups.items())):
        for cam, i in members:
            p = cams[cam][i]
            stem = p["stem"]
            if stem not in idx:
                by = defaultdict(list)
                for line in open(RESULTS / stem / "corridor" / "crops" / "index.jsonl"):
                    r = json.loads(line)
                    by[r["tid"]].append(r)
                idx[stem] = by
            rs = [r for t in p.get("tids", [p["tid"]]) for r in idx[stem].get(int(t), [])]
            rs.sort(key=lambda r: -r["score"])
            for r in rs[:max_crops]:
                rows.append((f"{stem}/corridor/crops/{r['file']}", pid, cam_ix[cam], p["cls"]))
            pid_of.setdefault(pid, []).append([cam, stem, int(p["tid"])])
    # identities with a single crop teach nothing
    cnt = defaultdict(int)
    for r in rows:
        cnt[r[1]] += 1
    keep = sorted(p for p, c in cnt.items() if c >= 2)
    remap = {p: k for k, p in enumerate(keep)}
    rows = [(f, remap[p], c, cls) for f, p, c, cls in rows if p in remap]
    info = {"cut": cut, "half": half, "identities": len(keep), "crops": len(rows), "cross_camera_links": n_cross,
            "multi_camera_ids": sum(1 for p in keep if len({m[0] for m in pid_of[p]}) > 1)}
    return rows, info


class Data:
    def __init__(self, rows, size, train=True):
        self.rows, self.size, self.train = rows, size, train

    def load(self, i):
        import cv2
        import numpy as np
        from surveillance import reid_backbone as RB
        f = self.rows[i][0]
        img = cv2.imread(str(RESULTS / f))
        if self.train:
            h, w = img.shape[:2]
            s = random.uniform(0.85, 1.0)
            ch, cw = max(8, int(h * s)), max(8, int(w * s))
            y, x = random.randint(0, h - ch), random.randint(0, w - cw)
            img = img[y:y + ch, x:x + cw]
            if random.random() < 0.5:
                img = img[:, ::-1]
            img = np.clip(img.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20), 0, 255)
            img = img.astype(np.uint8)
        x = RB.prepare([np.ascontiguousarray(img)], self.size)[0]
        if self.train and random.random() < 0.5:                         # random erasing
            _, H, W = x.shape
            eh, ew = int(H * random.uniform(0.1, 0.4)), int(W * random.uniform(0.1, 0.4))
            y0, x0 = random.randint(0, H - eh), random.randint(0, W - ew)
            x[:, y0:y0 + eh, x0:x0 + ew] = 0.0
        return x


def batches(rows, P, K, steps):
    """P identities x K crops; identities of one class group together (hard negatives), cross-camera ones first."""
    from surveillance.corridor.trajectories import group_of
    by_pid = defaultdict(list)
    for i, r in enumerate(rows):
        by_pid[r[1]].append(i)
    by_group = defaultdict(list)
    for pid, ix in by_pid.items():
        by_group[group_of(rows[ix[0]][3])].append(pid)
    groups = [g for g, v in by_group.items() if len(v) >= P]
    for _ in range(steps):
        g = random.choice(groups)
        pids = random.sample(by_group[g], P)
        out = []
        for p in pids:
            ix = by_pid[p]
            out += random.sample(ix, K) if len(ix) >= K else random.choices(ix, k=K)
        yield out


def batch_hard_triplet(f, y, margin=0.3):
    import torch
    import torch.nn.functional as F
    f = F.normalize(f, dim=1)
    d = 2 - 2 * f @ f.t()
    same = y[:, None] == y[None, :]
    pos = (d * same.float()).max(1).values
    neg = (d + 4.0 * same.float()).min(1).values
    return torch.relu(pos - neg + margin).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--P", type=int, default=8)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--half", choices=["first", "second"], default="first", help="timeline half to TRAIN on")
    ap.add_argument("--link-max", type=float, default=-3.0)
    ap.add_argument("--init", help="checkpoint to start from (default: the team's)")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--dry-run", action="store_true", help="build the pseudo-identities, run 2 tiny steps, save nothing")
    a = ap.parse_args()
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from surveillance import reid_backbone as RB
    from surveillance.embed import weights_path
    rows, info = pseudo_ids(link_max=a.link_max, half=a.half)
    print("pseudo-identities:", json.dumps(info))
    if a.dry_run:
        a.size, a.P, a.K, a.epochs = 128, 2, 2, 1
    init = Path(a.init) if a.init else weights_path()
    ck = torch.load(init, map_location="cpu", weights_only=True)
    model = RB.ReIDNet()
    model.load_state_dict(ck["state_dict"], strict=True)
    head = nn.Linear(RB.EMBED_DIM, info["identities"], bias=False)
    for prm in list(model.body[:5].parameters()):                     # stem + stage 1 stay as trained
        prm.requires_grad = False
    model.to(a.device).train()
    head.to(a.device).train()
    opt = torch.optim.Adam([{"params": [p for p in model.parameters() if p.requires_grad], "lr": 3.5e-5},
                            {"params": head.parameters(), "lr": 3.5e-4}], weight_decay=5e-4)
    data = Data(rows, a.size)
    steps_per_epoch = 2 if a.dry_run else max(1, len(rows) // (a.P * a.K))
    t0 = time.time()
    for ep in range(a.epochs):
        tot = 0.0
        for k, ix in enumerate(batches(rows, a.P, a.K, steps_per_epoch)):
            x = torch.from_numpy(np.stack([data.load(i) for i in ix])).to(a.device)
            y = torch.tensor([rows[i][1] for i in ix], device=a.device)
            feat = model.pool(model.body(x)).flatten(1)
            logits = head(model.neck(feat))
            loss = F.cross_entropy(logits, y, label_smoothing=0.1) + batch_hard_triplet(feat, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            if k % 50 == 0:
                print(f"epoch {ep + 1}/{a.epochs} step {k + 1}/{steps_per_epoch} loss {loss.item():.3f} "
                      f"({time.time() - t0:.0f} s)", flush=True)
        print(f"epoch {ep + 1}: mean loss {tot / steps_per_epoch:.3f}")
    if a.dry_run:
        print("dry run: nothing saved")
        return
    out = LAB / "candidates" / f"reid_dhaka_ft_{a.half}_{a.tag}.pth"      # git-ignored; never picked up automatically
    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.save({"backbone": RB.BACKBONE, "state_dict": model.cpu().state_dict(), "size": a.size,
                "scenes": f"dhaka corridor pseudo-labels, {a.half} half (cut t={info['cut']:.1f} s)",
                "train_ids": list(range(info["identities"])), "init": init.name, "info": info}, out)
    print(f"-> {out}  (evaluate with tools/reid_lab.py on the OTHER half before using it)")


if __name__ == "__main__":
    main()
