"""Post-processing of the ReID vectors before cross-camera matching (measured in docs/REID_DHAKA.md).

    centre   subtract each recording's mean vector: a camera's light, angle, background and phone push all of its
             vehicles' vectors the same way, and what they share says nothing about which vehicle is which
    whiten   PCA over every recording's centred vectors together (the day's own vehicles, no labels), keep
             `dim` directions, divide each by its spread (shrink=1: full whitening). Directions in which ALL
             vehicles vary a lot (size, viewing distance, blur) stop dominating the cosine.
Both are unsupervised: fitted on the vehicles being matched, no plate or label is used, so they can be refitted on
every build. Call AFTER duplicate merging and fragment joining (those keep the raw vectors and their thresholds)
and BEFORE match.fit_costs / match.link.
"""

import numpy as np


def postprocess(cameras, dim=1024, shrink=1.0, centre=True, whiten=True):
    """In place: every path's `vec` replaced by its centred, whitened, unit-length version. Returns a summary."""
    rows = [(cam, i) for cam, ps in cameras.items() for i, p in enumerate(ps) if p.get("vec") is not None]
    if len(rows) < 50:
        return {"applied": False, "reason": "too few vectors"}
    X = np.stack([np.asarray(cameras[c][i]["vec"], np.float64) for c, i in rows])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    stems = np.array([cameras[c][i].get("stem", c) for c, i in rows])
    if centre:
        for s in set(stems):
            m = stems == s
            X[m] -= X[m].mean(0)
    k = 0
    if whiten:
        mu = X.mean(0)
        _, S, Wt = np.linalg.svd(X - mu, full_matrices=False)
        k = int(min(dim, (S > 1e-8 * S[0]).sum()))
        X = (X - mu) @ (Wt[:k].T / (S[:k] ** shrink))
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    for (c, i), v in zip(rows, X.astype(np.float32)):
        cameras[c][i]["vec"] = v
    return {"applied": True, "vectors": len(rows), "recordings": len(set(stems)), "centre": centre,
            "whiten_dims": k, "shrink": shrink}
