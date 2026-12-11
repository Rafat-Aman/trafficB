"""Corridor 3D on the website: the page and its data (docs/CORRIDOR.md).

    GET /corridor                  the page (web/corridor.html). Signed out it opens as an empty shell, like every page
                                   (web/authgate.js asks for a sign-in before any data); a driver goes to the portal.
    GET /api/corridor/{file}       the files `tools/corridor.py build` wrote: scene.json, vehicles.json, stats.json,
                                   boxes/<recording>.json, thumbs/..., ground/<recording>.webp, video/<recording>.mp4. Staff only (controller or
                                   admin; the /api/ guard in server.py already answers 401 to a visitor and 403 to a
                                   driver). Videos answer byte ranges (Starlette's FileResponse), so the page can seek.

The files live in <data>/corridor/view/ on the server (copied there from the laptop: deploy/push_corridor.sh). They are
derived data: vehicle tracks, thumbnails and plate readings. Plate readings identify vehicle owners, which is why the
data is staff-only and never cached by a shared cache.
"""

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, RedirectResponse

WEB = Path(__file__).resolve().parents[1] / "web"
TYPES = {".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".mp4": "video/mp4"}


def resolve(base: Path, rel: str):
    """`rel` under `base`, or None: no '..', no absolute paths, no hidden files, only the known file types."""
    if not rel or rel.startswith("/") or "\\" in rel:
        return None
    parts = rel.split("/")
    if any(p in ("", ".", "..") or p.startswith(".") for p in parts):
        return None
    p = (base / rel).resolve()
    try:
        p.relative_to(base.resolve())
    except ValueError:
        return None
    if p.suffix.lower() not in TYPES or not p.is_file():
        return None
    return p


def make_router(current_user, require, controller="controller", admin="admin", data_dir=None, web_dir=None):
    router = APIRouter()
    staff = require(controller)
    page = (web_dir or WEB) / "corridor.html"
    base = Path(data_dir or ".") / "corridor" / "view"

    @router.get("/corridor")
    def corridor_page(user=Depends(current_user)):
        if user is not None and user["role"] not in (controller, admin):
            return RedirectResponse("/portal", status_code=302)
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    @router.get("/api/corridor/{rel:path}")
    def corridor_file(rel: str, user=Depends(staff)):
        p = resolve(base, rel)
        if p is None:
            raise HTTPException(404, "Not found")
        # (the /api/ guard marks every answer no-store: nothing from here stays in a cache after signing out)
        return FileResponse(p, media_type=TYPES[p.suffix.lower()], headers={"X-Content-Type-Options": "nosniff"})

    return router
