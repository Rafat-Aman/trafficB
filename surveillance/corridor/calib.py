"""Picture -> metres on the road for each recording's reference view, measured from the lane PAINT.

Why paint and nothing else: lane lines are evidence only when they are painted (project rule, see the memory note on
Bangladeshi lane discipline: vehicles straddle lines, so where they drive proves nothing). Paint also gives the scale:
the dashed lines repeat at a constant period along the road and sit a constant lane width apart.

Model: a pinhole camera (square pixels, principal point at the picture centre, no lens distortion: phone video is
already undistorted) at height h above a flat road, looking along the road. Ground frame: X metres across the road
(to the RIGHT of the direction of travel), Y metres along it (away from the camera), origin under the camera.
Unknowns: focal length f, pitch (look-down) theta, yaw psi, roll phi, height h, the lateral position X_k of every
chosen line, the dash period P and dash length L, and each dashed line's phase. The scale is fixed by ONE assumption,
the lane width LANE_W between two chosen neighbouring lines; with the pinhole constraint the along-road scale then
follows from the paint itself (the fitted P and the camera height are the checks: a footbridge camera sits 6-8 m up).

Steps:
    detect(bgr, boxes)   white-paint mask -> line segments -> vanishing point -> candidate lines ("rays" through the
                         vanishing point) with their dashes; an overlay numbers every ray
    a person (or the assistant, looking at the overlay) lists the rays that are this carriageway's lines, left to right
    fit(...)             least squares (robust) -> camera + lines + dash pattern; reprojection error in pixels
    overlay(...)         the fitted lines, dashes and a 10 m grid drawn on the picture, to check by eye

Known limit: with only lane lines the camera's ROLL is nearly unobservable (a small roll trades against yaw and the
lines still fit). The fit starts level and stays near it. Measured on a synthetic camera with 0.5 deg of roll: height
and pitch exact, ground positions off by at most 0.33 m across and 1.6% along over the whole picture out to 60 m
(tests/test_corridor.py). Vertical structures (vertical_vp) would fix the roll where enough of them are visible.

All pixels are WORK pixels of the reference view (surveillance/corridor/stabilize.py), the space every frame is
stabilised into.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

LANE_W = 3.5            # metres between neighbouring lane lines (assumed; the one scale assumption)
TOPHAT_K = 21           # px, top-hat kernel: keeps bright structures thinner than this
SAT_MAX = 70            # paint is white: low saturation
MIN_LEN = 10            # px, shortest Hough segment
VP_TOL_DEG = 1.5        # a segment "points at" the vanishing point within this angle
RAY_BIN_DEG = 0.15


# ------------------------------------------------------------------------------------------------ detection
def paint_mask(bgr, boxes=()):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (TOPHAT_K, TOPHAT_K)))
    road = th[th > 0]
    thr = max(18.0, float(np.percentile(road, 97)) * 0.6) if road.size else 25.0
    m = ((th > thr) & (sat < SAT_MAX)).astype(np.uint8) * 255
    for x1, y1, x2, y2 in boxes:
        m[max(0, int(y1)):int(y2) + 1, max(0, int(x1)):int(x2) + 1] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return m, th


def segments(mask):
    s = cv2.HoughLinesP(mask, 1, np.pi / 720, threshold=18, minLineLength=MIN_LEN, maxLineGap=3)
    return np.zeros((0, 4), np.float64) if s is None else s.reshape(-1, 4).astype(np.float64)


def _hline(seg):
    x1, y1, x2, y2 = seg
    l = np.cross([x1, y1, 1.0], [x2, y2, 1.0])
    return l / max(1e-12, math.hypot(l[0], l[1]))


def _agrees(segs, vp, tol_deg=VP_TOL_DEG):
    mid = (segs[:, :2] + segs[:, 2:]) / 2
    d = segs[:, 2:] - segs[:, :2]
    to = vp[None, :] - mid
    cosang = np.abs(np.sum(d * to, 1)) / (np.hypot(*d.T) * np.hypot(*to.T) + 1e-9)
    return cosang > math.cos(math.radians(tol_deg))


def vanishing_point(segs, iters=3000, seed=0):
    """RANSAC over pairs of segments, scored by the total length of the segments that point at the candidate."""
    rng = np.random.default_rng(seed)
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    p = lens / lens.sum()
    lines = np.array([_hline(s) for s in segs])
    best, best_score = None, -1
    for _ in range(iters):
        i, j = rng.choice(len(segs), 2, replace=False, p=p)
        v = np.cross(lines[i], lines[j])
        if abs(v[2]) < 1e-9:
            continue
        v = v[:2] / v[2]
        sc = lens[_agrees(segs, v)].sum()
        if sc > best_score:
            best, best_score = v, sc
    inl = _agrees(segs, best)
    # refine: least squares point closest to the inlier lines, weighted by length
    A = lines[inl][:, :2] * lens[inl, None]
    b = -lines[inl][:, 2] * lens[inl]
    vp = np.linalg.lstsq(A, b, rcond=None)[0]
    return vp, inl


def vertical_vp(bgr, vp_y, iters=4000, seed=1):
    """The vanishing point of VERTICAL structures (lamp posts, shelter pillars, building edges, bus corners).

    Why: equally spaced parallel lane lines with dashes of unknown period do not fix the focal length (a long lens
    far away fits the paint as well as a wide lens close up). Vertical edges converge below the picture of a camera
    that looks down; vertical is at a right angle to the road, so with square pixels and the principal point at the
    centre (u_y - cx)(u_z - cx) + (v_y - cy)(v_z - cy) + f^2 = 0 gives f. Returns (vp_z, n_inliers, f) or None."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 60, 160)
    s = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=40, minLineLength=max(30, h // 25), maxLineGap=3)
    if s is None:
        return None
    s = s.reshape(-1, 4).astype(np.float64)
    d = s[:, 2:] - s[:, :2]
    ang = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1])))       # 0 = vertical in the picture
    keep = (ang < 30) & ~_agrees(s, np.asarray(vp_y, float), 3.0)
    s = s[keep]
    if len(s) < 6:
        return None
    lens = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    lines = np.array([_hline(x) for x in s])
    rng = np.random.default_rng(seed)
    best, best_sc = None, -1
    p = lens / lens.sum()
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    for _ in range(iters):
        i, j = rng.choice(len(s), 2, replace=False, p=p)
        v = np.cross(lines[i], lines[j])
        if abs(v[2]) < 1e-12:
            continue
        v = v[:2] / v[2]
        if v[1] < h:                      # vertical structures converge BELOW a camera that looks down
            continue
        f2 = -((vp_y[0] - cx) * (v[0] - cx) + (vp_y[1] - cy) * (v[1] - cy))
        if f2 <= 0:
            continue
        sc = lens[_agrees(s, v, 1.0)].sum()
        if sc > best_sc:
            best, best_sc = v, sc
    if best is None:
        return None
    inl = _agrees(s, best, 1.0)
    A = lines[inl][:, :2] * lens[inl, None]
    b = -lines[inl][:, 2] * lens[inl]
    vz = np.linalg.lstsq(A, b, rcond=None)[0]
    f2 = -((vp_y[0] - cx) * (vz[0] - cx) + (vp_y[1] - cy) * (vz[1] - cy))
    if f2 <= 0:
        return None
    return vz, int(inl.sum()), float(math.sqrt(f2)), s[inl]


def _ray_dir(alpha):
    return np.array([math.sin(alpha), math.cos(alpha)])


def rays(segs, vp, inl, shape):
    """Candidate lines through the vanishing point: peaks of the length-weighted histogram of segment angles."""
    h, w = shape[:2]
    mid = (segs[inl, :2] + segs[inl, 2:]) / 2
    lens = np.hypot(segs[inl, 2] - segs[inl, 0], segs[inl, 3] - segs[inl, 1])
    ang = np.degrees(np.arctan2(mid[:, 0] - vp[0], mid[:, 1] - vp[1]))
    bins = np.arange(-90, 90 + RAY_BIN_DEG, RAY_BIN_DEG)
    hist, _ = np.histogram(ang, bins=bins, weights=lens)
    hist = np.convolve(hist, [0.25, 0.5, 1, 0.5, 0.25], mode="same")
    peaks = []
    for i in range(2, len(hist) - 2):
        if hist[i] >= 25 and hist[i] == hist[max(0, i - 4):i + 5].max():
            sel = np.abs(ang - (bins[i] + RAY_BIN_DEG / 2)) < 0.6
            a = float(np.average(ang[sel], weights=lens[sel])) if sel.any() else bins[i]
            peaks.append((a, float(hist[i])))
    peaks.sort()
    merged = []
    for a, s in peaks:
        if merged and a - merged[-1][0] < 0.5:
            if s > merged[-1][1]:
                merged[-1] = (a, s)
        else:
            merged.append((a, s))
    return [{"alpha_deg": round(a, 3), "support": round(s, 1)} for a, s in merged]


def _clip_ray(vp, alpha, shape):
    """t range (distance from the vanishing point) where the ray is inside the picture."""
    h, w = shape[:2]
    d = _ray_dir(alpha)
    ts = []
    for k, lim in ((0, 0.0), (0, w - 1.0), (1, 0.0), (1, h - 1.0)):
        if abs(d[k]) > 1e-9:
            t = (lim - vp[k]) / d[k]
            p = vp + d * t
            if -0.5 <= p[0] <= w - 0.5 and -0.5 <= p[1] <= h - 0.5 and t > 0:
                ts.append(t)
    if vp[0] >= 0 and vp[0] < w and vp[1] >= 0 and vp[1] < h:
        ts.append(0.0)
    return (min(ts), max(ts)) if len(ts) >= 2 else None


def profile(mask, vp, alpha, block=None, half=2):
    """Paint runs along a ray: [(start_xy, end_xy)] ordered from far (near the vanishing point) to near, the paint
    share of the visible ray, and the sampled paint points (for the line fit)."""
    rng = _clip_ray(vp, math.radians(alpha), mask.shape)
    if rng is None:
        return [], 0.0, []
    d = _ray_dir(math.radians(alpha))
    nrm = np.array([d[1], -d[0]])
    ts = np.arange(rng[0] + 2, rng[1] - 1, 1.0)
    on, valid, pts = [], [], []
    h, w = mask.shape[:2]
    for t in ts:
        c = vp + d * t
        hit = False
        ok = True
        for k in range(-half, half + 1):
            x, y = int(round(c[0] + nrm[0] * k)), int(round(c[1] + nrm[1] * k))
            if 0 <= x < w and 0 <= y < h:
                if block is not None and block[y, x]:
                    ok = False
                if mask[y, x]:
                    hit = True
        on.append(hit and ok)
        valid.append(ok)
        if hit and ok:
            pts.append(c.copy())
    on = np.array(on)
    raw = []
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and (on[j + 1] or (j + 2 < len(on) and on[j + 2])):
                j += 1
            raw.append([i, j])
            i = j + 1
        else:
            i += 1
    # a crack or worn paint splits one dash in two: a gap that is short next to the paint on both sides is not
    # the gap between dashes (that one is longer than a dash, also in perspective, where both shrink together)
    merged = []
    for i, j in raw:
        if merged:
            pi, pj = merged[-1]
            gap = i - pj - 1
            if gap <= max(2, 0.35 * min(pj - pi + 1, j - i + 1)) and all(valid[pj + 1:i]):
                merged[-1][1] = j
                continue
        merged.append([i, j])
    runs = []
    for i, j in merged:
        if j - i < 3:
            continue
        # an end next to a blocked (vehicle) sample or at the picture's edge is not a real dash end
        bad_a = i == 0 or not valid[i - 1]
        bad_b = j == len(on) - 1 or not valid[j + 1]
        runs.append((vp + d * ts[i], vp + d * ts[j], bad_a, bad_b, int(i), int(j)))
    share = float(on.sum()) / max(1, int(np.sum(valid)))
    return runs, share, pts


def detect(bgr, boxes=()):
    mask, th = paint_mask(bgr, boxes)
    segs = segments(mask)
    vp, inl = vanishing_point(segs)
    block = np.zeros(mask.shape, bool)
    for x1, y1, x2, y2 in boxes:
        block[max(0, int(y1)):int(y2) + 1, max(0, int(x1)):int(x2) + 1] = True
    out = []
    for k, r in enumerate(rays(segs, vp, inl, bgr.shape)):
        runs, share, pts = profile(mask, vp, r["alpha_deg"], block)
        out.append({"id": k, **r, "paint_share": round(share, 3), "n_runs": len(runs),
                    "runs": [[[round(float(a[0]), 1), round(float(a[1]), 1)], [round(float(b[0]), 1), round(float(b[1]), 1)],
                              bool(ba), bool(bb)] for a, b, ba, bb, _i, _j in runs],
                    "points": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts[::3]]})
    return {"vp": [round(float(vp[0]), 2), round(float(vp[1]), 2)], "n_segments": int(len(segs)),
            "n_vp_inliers": int(inl.sum()), "rays": out}, mask


def refine(bgr, det, chosen, band=6.0):
    """Re-measure the chosen lines on their own paint. The vanishing point of `detect` is shared by every white
    structure in the picture (the median kerb, the other carriageway), so a ray can run a pixel or two off its own
    paint and read its dashes in fragments. Here each chosen line is re-fitted (robust least squares) to the paint
    pixels within `band` px of its ray, the vanishing point is recomputed from the chosen lines only, and the
    dashes are read again along the corrected lines. Returns a det-like dict whose rays are only the chosen ones
    (same ids)."""
    boxes = det.get("boxes", [])
    mask, _ = paint_mask(bgr, boxes)
    vp = np.array(det["vp"], float)
    by = {r["id"]: r for r in det["rays"]}
    ys, xs = np.nonzero(mask)
    P = np.stack([xs, ys], 1).astype(np.float64)
    fitted = []
    for rid in chosen:
        a = math.radians(by[rid]["alpha_deg"])
        d = _ray_dir(a)
        n = np.array([d[1], -d[0]])
        dist = np.abs((P - vp) @ n)
        along = (P - vp) @ d
        sel = P[(dist < band) & (along > 0)]
        if len(sel) < 20:
            fitted.append((vp, d))
            continue
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        fitted.append((np.array([x0, y0], float), np.array([vx, vy], float)))
    L = []
    for p0, d in fitted:
        l = np.cross([p0[0], p0[1], 1.0], [p0[0] + d[0], p0[1] + d[1], 1.0])
        L.append(l / math.hypot(l[0], l[1]))
    L = np.array(L)
    vp2 = np.linalg.lstsq(L[:, :2], -L[:, 2], rcond=None)[0] if len(L) >= 2 else vp
    block = np.zeros(mask.shape, bool)
    for x1, y1, x2, y2 in boxes:
        block[max(0, int(y1)):int(y2) + 1, max(0, int(x1)):int(x2) + 1] = True
    out = []
    for rid, (p0, d) in zip(chosen, fitted):
        c = p0 - vp2
        alpha = math.degrees(math.atan2(c[0], c[1]))
        runs, share, pts = profile(mask, vp2, alpha, block)
        out.append({**by[rid], "alpha_deg": round(alpha, 4), "paint_share": round(share, 3), "n_runs": len(runs),
                    "runs": [[[round(float(a[0]), 1), round(float(a[1]), 1)], [round(float(b[0]), 1), round(float(b[1]), 1)],
                              bool(ba), bool(bb)] for a, b, ba, bb, _i, _j in runs],
                    "points": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts[::3]]})
    return {**det, "vp": [round(float(vp2[0]), 2), round(float(vp2[1]), 2)], "vp_all": det["vp"], "rays": out}


def draw_detection(bgr, det):
    img = bgr.copy()
    vp = np.array(det["vp"])
    for r in det["rays"]:
        a = math.radians(r["alpha_deg"])
        rng = _clip_ray(vp, a, img.shape)
        if rng is None:
            continue
        d = _ray_dir(a)
        p0, p1 = vp + d * rng[0], vp + d * rng[1]
        col = (0, 255, 255) if r["paint_share"] > 0.7 else (255, 0, 255)
        cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), col, 1, cv2.LINE_AA)
        for a_, b_, ba, bb in r["runs"]:
            cv2.circle(img, (int(a_[0]), int(a_[1])), 2, (0, 0, 255) if ba else (0, 255, 0), -1)
            cv2.circle(img, (int(b_[0]), int(b_[1])), 2, (0, 0, 255) if bb else (255, 128, 0), -1)
        lab = vp + d * (rng[1] - 14)
        cv2.putText(img, str(r["id"]), (int(lab[0]) - 6, int(lab[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, str(r["id"]), (int(lab[0]) - 6, int(lab[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


# ------------------------------------------------------------------------------------------------ camera model
def rotation(theta, psi, phi):
    """World -> camera rotation. World: X right (across), Y forward (along the road), Z up. Camera: x right, y down,
    z forward. theta = look-down angle, psi = yaw (positive turns the view to the right), phi = roll."""
    z = np.array([math.sin(psi) * math.cos(theta), math.cos(psi) * math.cos(theta), -math.sin(theta)])
    x = np.array([math.cos(psi), -math.sin(psi), 0.0])
    y = np.cross(z, x)
    c, s = math.cos(phi), math.sin(phi)
    x, y = c * x + s * y, -s * x + c * y
    return np.stack([x, y, z])


class Camera:
    def __init__(self, f, theta, psi, phi, h, size):
        self.f, self.theta, self.psi, self.phi, self.h = f, theta, psi, phi, h
        self.w, self.hgt = size
        self.cx, self.cy = (self.w - 1) / 2.0, (self.hgt - 1) / 2.0
        self.R = rotation(theta, psi, phi)
        self.C = np.array([0.0, 0.0, h])

    def project(self, X, Y, Z=0.0):
        P = np.stack(np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float), np.asarray(Z, float)), -1)
        pc = (P - self.C) @ self.R.T
        z = pc[..., 2]
        return np.stack([self.f * pc[..., 0] / z + self.cx, self.f * pc[..., 1] / z + self.cy], -1), z

    def ground(self, u, v):
        """Ground (X, Y) of picture points; NaN for points at or above the horizon."""
        u, v = np.asarray(u, float), np.asarray(v, float)
        rc = np.stack([(u - self.cx) / self.f, (v - self.cy) / self.f, np.ones_like(u)], -1)
        rw = rc @ self.R
        s = np.where(rw[..., 2] < -1e-9, -self.h / np.where(rw[..., 2] < -1e-9, rw[..., 2], -1), np.nan)
        return self.C[0] + s * rw[..., 0], self.C[1] + s * rw[..., 1]

    def H_img_to_ground(self):
        """3x3 homography: picture (u, v, 1) -> ground (X, Y, 1)."""
        K = np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])
        # ground -> picture: K [r1 r2 t], t = -R C
        t = -self.R @ self.C
        G = K @ np.column_stack([self.R[:, 0], self.R[:, 1], t])
        Hi = np.linalg.inv(G)
        return Hi / Hi[2, 2]

    def params(self):
        return {"f": self.f, "theta_deg": math.degrees(self.theta), "psi_deg": math.degrees(self.psi),
                "phi_deg": math.degrees(self.phi), "height_m": self.h, "size": [self.w, self.hgt],
                "hfov_deg": math.degrees(2 * math.atan(self.w / 2 / self.f))}


# ------------------------------------------------------------------------------------------------ fitting
class _Result:
    def __init__(self, x, fun, cost):
        self.x, self.fun, self.cost = x, fun, cost


def least_squares(fun, x0, f_scale=2.0, max_iter=300):
    """Levenberg-Marquardt with the soft-L1 robust loss (as iteratively reweighted least squares) and a numeric
    Jacobian: enough for ~15 parameters and a few thousand residuals, and no SciPy in the project's venv."""
    x = np.array(x0, float)

    def sw(r):                      # square root of the soft-L1 weight
        return (1.0 + (r / f_scale) ** 2) ** -0.25

    def loss(r):
        return float(np.sum(2.0 * f_scale ** 2 * (np.sqrt(1.0 + (r / f_scale) ** 2) - 1.0)))

    r = fun(x)
    cost = loss(r)
    lam = 1e-3
    for _ in range(max_iter):
        J = np.empty((r.size, x.size))
        for j in range(x.size):
            dx = 1e-6 * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] += dx
            J[:, j] = (fun(xp) - r) / dx
        w = sw(r)
        Jw, rw = J * w[:, None], r * w
        A, g = Jw.T @ Jw, Jw.T @ rw
        D = np.diag(np.diag(A) + 1e-12)
        improved = False
        for _ in range(12):
            try:
                step = np.linalg.solve(A + lam * D, -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            xn = x + step
            rn = fun(xn)
            cn = loss(rn)
            if cn < cost:
                done = cost - cn < 1e-9 * max(1.0, cost)
                x, r, cost = xn, rn, cn
                lam = max(lam / 3.0, 1e-12)
                improved = True
                break
            lam *= 5.0
        if not improved or done:
            break
    return _Result(x, r, cost)


def _unpack(x, m, dashed, ref):
    f, th, ps, ph, h = math.exp(x[0]), x[1], x[2], x[3], math.exp(x[4])
    xa = x[5]
    g = list(x[6:6 + m - 2])
    gk = []
    it = iter(g)
    for k in range(m):
        if k == ref[0]:
            gk.append(0.0)
        elif k == ref[1]:
            gk.append(1.0)
        else:
            gk.append(next(it))
    X = [xa + LANE_W * v for v in gk]
    P, L = math.exp(x[6 + m - 2]), math.exp(x[7 + m - 2])
    ph_d = dict(zip(dashed, x[8 + m - 2:8 + m - 2 + len(dashed)]))
    return f, th, ps, ph, h, X, P, L, ph_d


def fit(det, chosen, size, kinds=None, ref_pair=None, f_inits=(0.55, 0.75, 1.0, 1.4, 2.0, 3.0),
        f_prior=None, f_sigma=0.05, p_prior=None, p_sigma=0.02, use_dashes=True, h_prior=None, h_sigma=0.03):
    """chosen: ray ids of this carriageway's lines, LEFT to RIGHT as seen along the direction of travel.
    kinds: per chosen line "dash" or "solid" (default: dashed when its paint share is under 0.7).
    ref_pair: indices (into chosen) of the two neighbouring lines LANE_W apart (default: the first two dashed ones).
    f_prior: focal length (work px) from the lens or from vertical structures, with relative sigma f_sigma. Needed:
    lane lines and dashes of unknown period cannot fix the focal length on their own (see vertical_vp).
    p_prior: the dash period (m) measured at another view of the same road, with relative sigma p_sigma; then the
    paint fixes the focal length instead (a zoomed recording).
    h_prior: the camera height (m) fitted on another recording from the same footbridge, with relative sigma
    h_sigma: with lines and the lane width it fixes the focal length of a zoomed recording.
    use_dashes=False fits the lines only. Recommended: matching dash ends to dash numbers can lock onto the wrong
    pairing (seen on Shewra C001: 2.6 m "dashes" fitted where the paint is ~4 m), and the lines with a known focal
    length (or height) already fix the camera; measure_dashes() then reads the dash pattern off the fitted camera.
    Returns a dict with the camera, lines, dash pattern and residuals."""
    rays_by = {r["id"]: r for r in det["rays"]}
    lines = [rays_by[i] for i in chosen]
    m = len(lines)
    if kinds is None:
        kinds = ["dash" if r["paint_share"] < 0.7 else "solid" for r in lines]
    dashed = [k for k in range(m) if kinds[k] == "dash"]
    if ref_pair is None:
        dd = [k for k in dashed if k + 1 in dashed]
        ref_pair = (dd[0], dd[0] + 1) if dd else (0, 1)
    pts = [np.array(r["points"], float) for r in lines]
    ends = []          # (line k, is_end, (u, v))
    for k in (dashed if use_dashes else []):
        for a, b, ba, bb in lines[k]["runs"]:
            # a is the far end of a run (nearer the vanishing point), b the near end. Along the direction of travel
            # (away from the camera) a dash starts at its NEAR end and finishes at its FAR end.
            if not bb:
                ends.append((k, 0, np.array(b)))
            if not ba:
                ends.append((k, 1, np.array(a)))
    W, Hh = size
    vp = np.array(det["vp"])
    best = None
    if f_prior:
        f_inits = (f_prior / max(W, Hh),)
    for fi in f_inits:
        f0 = fi * max(W, Hh)
        cx, cy = (W - 1) / 2.0, (Hh - 1) / 2.0
        th0 = math.atan2(cy - vp[1], f0)
        ps0 = math.atan2(-(vp[0] - cx) * math.cos(th0), f0)
        cam = Camera(f0, th0, ps0, 0.0, 1.0, size)
        Xs = []
        for p in pts:
            q = p[np.argmax(p[:, 1])] if len(p) else None
            Xs.append(float(cam.ground(q[0], q[1])[0]) if q is not None else 0.0)
        a, b = ref_pair
        sc = LANE_W / max(1e-6, abs(Xs[b] - Xs[a]))
        h0 = sc
        Xs = [v * sc for v in Xs]
        g0 = [(Xs[k] - Xs[a]) / LANE_W for k in range(m) if k not in ref_pair]
        x0 = [math.log(f0), th0, ps0, 0.0, math.log(h0), Xs[a]] + g0 + [math.log(9.0), math.log(3.0)]
        # dash phases from the observed starts
        cam = Camera(f0, th0, ps0, 0.0, h0, size)
        for k in dashed:
            ys = [float(cam.ground(e[2][0], e[2][1])[1]) for e in ends if e[0] == k and e[1] == 0]
            x0.append(float(np.nanmedian(ys)) % 9.0 if ys else 0.0)
        x0 = np.array(x0)

        def resid(x):
            f, th, ps, ph, h, X, P, L, phd = _unpack(x, m, dashed, ref_pair)
            cam = Camera(f, th, ps, ph, h, size)
            out = []
            for k, p in enumerate(pts):
                if not len(p):
                    continue
                gx, gy = cam.ground(p[:, 0], p[:, 1])
                ok = np.isfinite(gy)
                pr, z = cam.project(np.full(ok.sum(), X[k]), gy[ok])
                r = np.linalg.norm(pr - p[ok], axis=1)
                out.append(np.where(z > 0, r, 50.0))
                if (~ok).any():
                    out.append(np.full((~ok).sum(), 50.0))
            for k, is_end, e in ends:
                gx, gy = cam.ground(e[0], e[1])
                if not np.isfinite(gy):
                    out.append(np.array([50.0, 50.0]))
                    continue
                off = L if is_end else 0.0
                n = round((float(gy) - phd[k] - off) / P)
                ym = phd[k] + n * P + off
                pr, z = cam.project(X[k], ym)
                out.append((pr - e) if z > 0 else np.array([50.0, 50.0]))
            if f_prior:      # one sigma costs as much as a 20 px residual
                out.append(np.array([20.0 * math.log(f / f_prior) / f_sigma]))
            if p_prior:
                out.append(np.array([20.0 * math.log(P / p_prior) / p_sigma]))
            if h_prior:
                out.append(np.array([20.0 * math.log(h / h_prior) / h_sigma]))
            return np.concatenate([np.ravel(v) for v in out])

        try:
            res = least_squares(resid, x0, f_scale=2.0)
        except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError):
            continue
        cost = float(np.median(np.abs(res.fun)))
        if best is None or res.cost < best[0].cost:
            best = (res, cost, fi)
    res, med, fi = best
    f, th, ps, ph, h, X, P, L, phd = _unpack(res.x, m, dashed, ref_pair)
    cam = Camera(f, th, ps, ph, h, size)
    r = np.abs(res.fun)
    return {"camera": cam.params(), "H_img_to_ground": cam.H_img_to_ground().round(10).tolist(),
            "lines": [{"ray": int(chosen[k]), "kind": kinds[k], "X": round(X[k], 3)} for k in range(m)],
            "lane_w_assumed": LANE_W, "ref_pair": list(ref_pair),
            "spacings": [round(X[k + 1] - X[k], 3) for k in range(m - 1)],
            "dash": {"period": round(P, 3), "length": round(L, 3),
                     "phase": {str(chosen[k]): round(v % P, 3) for k, v in phd.items()}},
            "residual_px": {"median": round(float(np.median(r)), 3), "p90": round(float(np.percentile(r, 90)), 3),
                            "n": int(len(r))},
            "n_dash_ends": len(ends), "f_init": fi, "vp": det["vp"], "dashes_used": bool(ends),
            "priors": {"f": f_prior, "f_sigma": f_sigma if f_prior else None,
                       "height": h_prior, "h_sigma": h_sigma if h_prior else None,
                       "dash_period": p_prior, "p_sigma": p_sigma if p_prior else None}}


def measure_dashes(cal, det):
    """The dash pattern read off a fitted camera: every detected dash whose two ends are real (not cut by a
    vehicle or the picture's edge) is mapped to the ground; returns median dash length, gap and period (m) with
    the counts, per line and over all dashed lines."""
    cam = camera_from(cal)
    by = {r["id"]: r for r in det["rays"]}
    lens, gaps, per = [], [], {}
    for ln in cal["lines"]:
        if ln["kind"] != "dash":
            continue
        runs = by[ln["ray"]]["runs"]
        ys = []
        for a, b, ba, bb in runs:
            ya = float(cam.ground(a[0], a[1])[1])        # far end
            yb = float(cam.ground(b[0], b[1])[1])        # near end
            ys.append((yb, ya, not bb, not ba))
        ys.sort()
        L = [y1 - y0 for y0, y1, ok0, ok1 in ys if ok0 and ok1 and np.isfinite(y0) and np.isfinite(y1)]
        G = [ys[i + 1][0] - ys[i][1] for i in range(len(ys) - 1) if ys[i][3] and ys[i + 1][2]]
        per[str(ln["ray"])] = {"dashes": [round(v, 2) for v in L], "gaps": [round(v, 2) for v in G]}
        lens += L
        gaps += G
    med = lambda v: round(float(np.median(v)), 3) if v else None
    out = {"length": med(lens), "gap": med(gaps), "n_dashes": len(lens), "n_gaps": len(gaps), "per_line": per}
    if out["length"] and out["gap"]:
        out["period"] = round(out["length"] + out["gap"], 3)
    return out


def dash_period_acf(cal, bgr, boxes=(), step=0.05, max_y=60.0):
    """Dash period (m) from the autocorrelation of the paint along every dashed line, in GROUND metres. Robust to
    worn, split or partly hidden dashes, which shift where a dash seems to end but not where the next one starts.
    Returns (period, per-line periods)."""
    cam = camera_from(cal)
    mask, _ = paint_mask(bgr, boxes)
    m = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0
    block = np.zeros(mask.shape, bool)
    for x1, y1, x2, y2 in boxes:
        block[max(0, int(y1)):int(y2) + 1, max(0, int(x1)):int(x2) + 1] = True
    h, w = mask.shape
    per = {}
    for ln in cal["lines"]:
        if ln["kind"] != "dash":
            continue
        ys = np.arange(1.0, max_y, step)
        uv, z = cam.project(np.full(len(ys), ln["X"]), ys)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        sig = np.full(len(ys), np.nan)
        sig[ok] = m[v[ok], u[ok]].astype(float)
        sig[ok & block[np.clip(v, 0, h - 1), np.clip(u, 0, w - 1)]] = np.nan
        # stop where the line gets too far to resolve (one pixel covers more than 0.25 m)
        dvdy = np.abs(np.gradient(uv[:, 1], ys))
        sig[dvdy < 4.0] = np.nan                         # under 4 px per metre: too coarse
        good = np.isfinite(sig)
        if good.sum() < 200:
            continue
        x = np.where(good, sig - np.nanmean(sig), 0.0)
        g = good.astype(float)
        lags = np.arange(int(2.0 / step), int(15.0 / step))
        ac = np.array([np.sum(x[:-L] * x[L:]) / max(1.0, np.sum(g[:-L] * g[L:])) for L in lags])
        ac /= max(1e-9, np.sum(x * x) / max(1.0, g.sum()))
        i = int(np.argmax(ac))
        if ac[i] < 0.2:
            continue
        # the first strong peak (a multiple of the period can be as high)
        peaks = [k for k in range(1, len(ac) - 1) if ac[k] >= ac[k - 1] and ac[k] >= ac[k + 1] and ac[k] >= 0.7 * ac[i]]
        k = peaks[0] if peaks else i
        off = 0.0
        if 0 < k < len(ac) - 1:          # parabolic refinement (the curvature is negative at a peak)
            a, b, c = ac[k - 1], ac[k], ac[k + 1]
            d = a - 2 * b + c
            if d < -1e-9:
                off = float(np.clip(0.5 * (a - c) / d, -1.0, 1.0))
        per[str(ln["ray"])] = {"period": round(float((lags[k] + off) * step), 3), "peak": round(float(ac[k]), 3),
                               "metres_used": round(float(good.sum() * step), 1)}
    vals = [v["period"] for v in per.values()]
    return (round(float(np.median(vals)), 3) if vals else None), per


def camera_from(cal):
    c = cal["camera"]
    return Camera(c["f"], math.radians(c["theta_deg"]), math.radians(c["psi_deg"]), math.radians(c["phi_deg"]),
                  c["height_m"], tuple(c["size"]))


def draw_fit(bgr, cal, grid=10.0, y_max=200.0):
    img = bgr.copy()
    cam = camera_from(cal)
    xs = [ln["X"] for ln in cal["lines"]]
    x_lo, x_hi = min(xs) - 4, max(xs) + 4
    ys = np.linspace(0.5, y_max, 400)
    for yv in np.arange(0, y_max + 1e-6, grid):          # 10 m grid
        p, z = cam.project(np.linspace(x_lo, x_hi, 30), np.full(30, yv))
        p = p[z > 0]
        if len(p) > 1:
            cv2.polylines(img, [p.astype(np.int32).reshape(-1, 1, 2)], False, (80, 80, 80), 1, cv2.LINE_AA)
            cv2.putText(img, f"{int(yv)}m", tuple(p[-1].astype(int) + [3, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (255, 255, 255), 1)
    P, L = cal["dash"]["period"], cal["dash"]["length"]
    meas = cal.get("dash_measured") or {}
    if meas.get("period") and meas.get("length") and not cal.get("dashes_used", True):
        P, L = meas["period"], meas["length"]
    for ln in cal["lines"]:
        p, z = cam.project(np.full(len(ys), ln["X"]), ys)
        p = p[z > 0]
        cv2.polylines(img, [p.astype(np.int32).reshape(-1, 1, 2)], False, (0, 200, 255), 1, cv2.LINE_AA)
        if ln["kind"] == "dash" and cal.get("dashes_used", True):
            ph = cal["dash"]["phase"].get(str(ln["ray"]), 0.0)
            for n in range(0, int(y_max / P) + 1):
                y0 = ph + n * P
                q, z = cam.project(np.full(2, ln["X"]), np.array([y0, y0 + L]))
                if (z > 0).all():
                    cv2.line(img, tuple(q[0].astype(int)), tuple(q[1].astype(int)), (0, 0, 255), 2, cv2.LINE_AA)
    c = cal["camera"]
    txt = (f"h {c['height_m']:.2f} m  f {c['f']:.0f}px (hfov {c['hfov_deg']:.0f})  pitch {c['theta_deg']:.1f}  "
           f"dash {L:.2f} m every {P:.2f} m  lanes {cal['spacings']}  res {cal['residual_px']['median']:.2f}px")
    cv2.putText(img, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
    cv2.putText(img, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img
