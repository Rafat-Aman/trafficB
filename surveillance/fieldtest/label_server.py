"""The plate-labelling web page, built to be opened from a phone, including from outside the home network.

Security model (docs/LABELLING.md explains how to use it):
  * HTTPS. The server refuses to listen beyond this computer without TLS. `make_certs` creates a private CA and a
    server certificate; the CA's private key is never written to disk, so nothing can ever sign another certificate
    with it (installing the CA on a phone only vouches for this one server certificate).
  * One password, generated or chosen at setup, stored only as a scrypt hash (n=2^14, r=8) in a 0600 file under
    ~/.config/dhaka-traffic/label/ (outside the repo and off the NTFS data drive, where file modes do not hold).
  * Session cookie `__Host-plate-label`: random 256-bit token, HttpOnly, Secure, SameSite=Strict; 8 h idle, 3 days
    at most; kept in memory, so restarting the server signs everyone out.
  * Login limits: 5 failures per address in 15 min, 30 failures from all addresses in an hour (then login waits,
    restart the server to clear it); every failure also waits 1 s.
  * Every POST needs the `X-Label: 1` header (a page on another site cannot send it without a CORS grant, which this
    server never gives) and, when the browser says so, Sec-Fetch-Site same-origin.
  * Data and images need a session. Images are looked up by item id in the index; no path ever comes from a client.
  * Strict CSP (no inline script, nothing from other sites), no framing, no referrer, no API docs, no server banner,
    request bodies capped at 8 KB.
"""
import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import socket
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

from . import labelling as L

log = logging.getLogger("plate-label")

WEB = Path(__file__).with_name("label_web")
CONFIG = Path(os.environ.get("LABEL_CONFIG_DIR") or (Path.home() / ".config" / "dhaka-traffic" / "label"))
COOKIE = "__Host-plate-label"
IDLE, MAX_AGE = 8 * 3600, 3 * 24 * 3600
PER_IP, ALL_IPS = (5, 15 * 60), (30, 60 * 60)        # (failures, window in s)
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}
MAX_BODY = 8192
STATIC = {"label.js": "text/javascript; charset=utf-8", "login.js": "text/javascript; charset=utf-8",
          "label.css": "text/css; charset=utf-8"}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; "
       "form-action 'self'; base-uri 'none'; frame-ancestors 'none'")
_WORDS = "abcdefghjkmnpqrstuvwxyz23456789"   # no 0/o, 1/l/i: easy to type on a phone


# ------------------------------------------------------------------ secrets on disk

def write_private(path, data):
    """Write bytes so only this user can read them (0600, folder 0700), atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def new_password():
    """20 random characters in 5 groups (about 99 bits), e.g. 'k7wq-m2pd-x9ht-r4ne-b3ja'."""
    chars = "".join(secrets.choice(_WORDS) for _ in range(20))
    return "-".join(chars[i:i + 4] for i in range(0, 20, 4))


def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, dklen=32, maxmem=64 * 1024 * 1024, **SCRYPT)
    return {"kdf": "scrypt", **SCRYPT, "salt": salt.hex(), "hash": dk.hex(), "created": L.now_dhaka()}


def check_password(password, rec):
    if not isinstance(password, str) or not password or len(password) > 256:
        return False
    dk = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(rec["salt"]), n=rec["n"], r=rec["r"],
                        p=rec["p"], dklen=32, maxmem=64 * 1024 * 1024)
    return hmac.compare_digest(dk.hex(), rec["hash"])


def save_auth(rec, config=None):
    write_private(Path(config or CONFIG) / "auth.json", (json.dumps(rec) + "\n").encode())


def load_auth(config=None):
    path = Path(config or CONFIG) / "auth.json"
    return json.loads(path.read_text()) if path.exists() else None


# ------------------------------------------------------------------ certificates

def lan_ip():
    """This computer's address on the home network (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def _is_ip(h):
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        return False


def fingerprint(cert):
    from cryptography.hazmat.primitives import hashes
    return ":".join(f"{b:02X}" for b in cert.fingerprint(hashes.SHA256()))


def make_certs(hosts, config=None, days=365):
    """A private CA (its key is used once, then discarded) and a server certificate for `hosts` (names or IPs).
    Writes ca.crt, server.crt, server.key (0600) and cert.json; returns the CA's SHA-256 fingerprint."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    config = Path(config or CONFIG)
    hosts = list(dict.fromkeys(h.strip() for h in hosts if h and h.strip()))
    now = datetime.now(timezone.utc)
    start, end = now - timedelta(minutes=5), now + timedelta(days=days)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"Plate labeller private CA {now:%Y-%m-%d %H:%M}")])
    usage = dict(content_commitment=False, key_encipherment=False, data_encipherment=False, key_agreement=False,
                 encipher_only=False, decipher_only=False)
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name).public_key(ca_key.public_key())
          .serial_number(x509.random_serial_number()).not_valid_before(start).not_valid_after(end)
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=False, key_cert_sign=True, crl_sign=True, **usage), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
          .sign(ca_key, hashes.SHA256()))
    key = ec.generate_private_key(ec.SECP256R1())
    sans = [x509.IPAddress(ipaddress.ip_address(h)) if _is_ip(h) else x509.DNSName(h) for h in hosts]
    cert = (x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "plate-labeller")]))
            .issuer_name(ca_name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(start).not_valid_after(end)
            .add_extension(x509.SubjectAlternativeName(sans), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=False, crl_sign=False, **usage), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    del ca_key                                   # never stored: nothing can sign another certificate with this CA
    pem = serialization.Encoding.PEM
    write_private(config / "server.key", key.private_bytes(pem, serialization.PrivateFormat.PKCS8,
                                                           serialization.NoEncryption()))
    write_private(config / "server.crt", cert.public_bytes(pem))
    write_private(config / "ca.crt", ca.public_bytes(pem))
    fp = fingerprint(ca)
    write_private(config / "cert.json", (json.dumps({"hosts": hosts, "created": L.now_dhaka(), "ca_sha256": fp,
                                                     "valid_until": end.date().isoformat()}) + "\n").encode())
    return fp


def cert_info(config=None):
    path = Path(config or CONFIG) / "cert.json"
    return json.loads(path.read_text()) if path.exists() else None


# ------------------------------------------------------------------ sessions and login limits

def _h(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Sessions:
    def __init__(self, clock=time.time):
        self.clock, self.live = clock, {}

    def create(self):
        token, now = secrets.token_urlsafe(32), self.clock()
        self.live[_h(token)] = [now, now]
        return token

    def valid(self, token):
        if not token or len(token) > 128:
            return False
        key, now = _h(token), self.clock()
        rec = self.live.get(key)
        if rec is None:
            return False
        if now - rec[1] > IDLE or now - rec[0] > MAX_AGE:
            del self.live[key]
            return False
        rec[1] = now
        return True

    def drop(self, token):
        if token:
            self.live.pop(_h(token), None)


class Limiter:
    def __init__(self, clock=time.time):
        self.clock, self.by_ip, self.everyone = clock, {}, deque()

    @staticmethod
    def _trim(dq, window, now):
        while dq and now - dq[0] > window:
            dq.popleft()

    def retry_after(self, ip):
        """0 when a login may be tried now, else seconds to wait."""
        now = self.clock()
        mine = self.by_ip.get(ip, deque())
        self._trim(mine, PER_IP[1], now)
        self._trim(self.everyone, ALL_IPS[1], now)
        waits = []
        if len(mine) >= PER_IP[0]:
            waits.append(PER_IP[1] - (now - mine[0]))
        if len(self.everyone) >= ALL_IPS[0]:
            waits.append(ALL_IPS[1] - (now - self.everyone[0]))
        return int(max(waits)) + 1 if waits else 0

    def failed(self, ip):
        now = self.clock()
        for other in [k for k, dq in self.by_ip.items() if not dq or now - dq[-1] > PER_IP[1]]:
            del self.by_ip[other]
        self.by_ip.setdefault(ip, deque()).append(now)
        self.everyone.append(now)

    def succeeded(self, ip):
        self.by_ip.pop(ip, None)


class TooBig(Exception):
    pass


async def read_json(request, cap=MAX_BODY):
    length = request.headers.get("content-length")
    if length is not None and (not length.isdigit() or int(length) > cap):
        raise TooBig
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > cap:
            raise TooBig
    try:
        return json.loads(bytes(data) or b"{}")
    except ValueError:
        return None


# ------------------------------------------------------------------ the app

def create_app(results=L.RESULTS, labels_dir=L.LABELS, auth=None, *, tls=True, config=None, fail_delay=1.0,
               clock=time.time):
    labels_dir = Path(labels_dir)
    auth = auth or load_auth(config)
    if not auth:
        raise RuntimeError("no password yet: run  tools/label_plates.py setup")
    split_info = L.load_split(labels_dir / "split.json")
    items = L.build_items(results, split_info)
    queues = {s: L.order(items, s) for s in L.SPLITS}
    where = {iid: pos for q in queues.values() for pos, iid in enumerate(q)}
    store = L.LabelStore(labels_dir / "plates.jsonl")
    L.backup(store.path)
    sessions, limiter = Sessions(clock), Limiter(clock)
    ca_file = Path(config or CONFIG) / "ca.crt"

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.items, app.state.queues, app.state.store, app.state.sessions = items, queues, store, sessions

    @app.middleware("http")
    async def security_headers(request, call_next):
        resp = await call_next(request)
        h = resp.headers
        h["Content-Security-Policy"] = CSP
        h["X-Content-Type-Options"] = "nosniff"
        h["X-Frame-Options"] = "DENY"
        h["Referrer-Policy"] = "no-referrer"
        h["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
        h["Cross-Origin-Opener-Policy"] = "same-origin"
        h["Cross-Origin-Resource-Policy"] = "same-origin"
        h["X-Robots-Tag"] = "noindex, nofollow"
        if tls:
            h["Strict-Transport-Security"] = "max-age=31536000"
        if "cache-control" not in h:
            h["Cache-Control"] = "no-store"
        return resp

    def signed_in(request):
        return sessions.valid(request.cookies.get(COOKIE))

    def same_site(request):
        site = request.headers.get("sec-fetch-site")
        return request.headers.get("x-label") == "1" and site in (None, "same-origin", "none")

    def refuse(status, message, **headers):
        return JSONResponse({"error": message}, status_code=status, headers=headers or None)

    def done(split):
        return sum(1 for i in queues[split] if store.get(i))

    def payload(it):
        lab, blind = store.get(it.iid), it.split in L.BLIND
        sug = None
        if not blind:
            sug = {**(L.suggestion(it.v4_text) or {}), "text": it.v4_text, "confidence": round(it.v4_conf, 2)}
        return {"id": it.iid, "split": it.split, "blind": blind, "pos": where[it.iid], "total": len(queues[it.split]),
                "done": done(it.split), "video": it.video, "track": it.tid, "width": round(it.width),
                "vehicle": it.cls, "images": [{"kind": k, "url": f"/img/{it.iid}/{k}"} for k in L.KINDS if k in it.images],
                "suggestion": sug,
                "label": {k: lab.get(k) for k in ("status", "district", "metro", "letter", "digits", "at")} if lab else None}

    @app.get("/")
    async def home(request: Request):
        if not signed_in(request):
            return RedirectResponse("/login", status_code=303)
        return FileResponse(WEB / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/login")
    async def login_page():
        return FileResponse(WEB / "login.html", media_type="text/html; charset=utf-8")

    @app.get("/static/{name}")
    async def static(name: str):
        if name not in STATIC:
            return refuse(404, "not found")
        return FileResponse(WEB / name, media_type=STATIC[name], headers={"Cache-Control": "no-cache"})

    @app.get("/ca.crt")
    async def ca_certificate():
        """The CA certificate (public, no secret in it) for installing on a phone. Served as DER."""
        if not (tls and ca_file.exists()):
            return refuse(404, "not found")
        from cryptography import x509
        from cryptography.hazmat.primitives import serialization
        der = x509.load_pem_x509_certificate(ca_file.read_bytes()).public_bytes(serialization.Encoding.DER)
        return Response(der, media_type="application/x-x509-ca-cert",
                        headers={"Content-Disposition": 'attachment; filename="plate-labeller-ca.crt"'})

    @app.post("/api/login")
    async def login(request: Request):
        if not same_site(request):
            return refuse(403, "refused")
        ip = request.client.host if request.client else "?"
        wait = limiter.retry_after(ip)
        if wait:
            return refuse(429, f"Too many wrong passwords. Try again in about {wait // 60 + 1} min.",
                          **{"Retry-After": str(wait)})
        try:
            body = await read_json(request)
        except TooBig:
            return refuse(413, "too big")
        password = body.get("password") if isinstance(body, dict) else None
        ok = await run_in_threadpool(check_password, password, auth)
        if not ok:
            limiter.failed(ip)
            log.warning("wrong password from %s", ip)
            if fail_delay:
                await asyncio.sleep(fail_delay)
            return refuse(401, "Wrong password.")
        limiter.succeeded(ip)
        resp = JSONResponse({"ok": True})
        resp.set_cookie(COOKIE, sessions.create(), max_age=MAX_AGE, path="/", secure=True, httponly=True,
                        samesite="strict")
        log.info("signed in from %s", ip)
        return resp

    @app.post("/api/logout")
    async def logout(request: Request):
        if not same_site(request):
            return refuse(403, "refused")
        sessions.drop(request.cookies.get(COOKIE))
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(COOKIE, path="/", secure=True, httponly=True, samesite="strict")
        return resp

    @app.get("/api/summary")
    async def summary(request: Request):
        if not signed_in(request):
            return refuse(401, "sign in")
        return {"splits": [{"name": s, "blind": s in L.BLIND, "total": len(queues[s]), "done": done(s)}
                           for s in L.SPLITS],
                "districts": L.district_options(), "letters": L.letter_options()}

    @app.get("/api/next")
    async def next_item(request: Request, split: str = "", after: int = -1):
        if not signed_in(request):
            return refuse(401, "sign in")
        if split not in queues:
            return refuse(400, "unknown set")
        q = queues[split]
        pos = L.next_position(q, store, after if -1 <= after < len(q) else -1)
        if pos is None:
            return {"finished": True, "split": split, "total": len(q), "done": done(split)}
        return payload(items[q[pos]])

    @app.get("/api/item/{iid}")
    async def one_item(request: Request, iid: str):
        if not signed_in(request):
            return refuse(401, "sign in")
        it = items.get(iid)
        return payload(it) if it else refuse(404, "not found")

    @app.post("/api/label")
    async def save_label(request: Request):
        if not same_site(request):
            return refuse(403, "refused")
        if not signed_in(request):
            return refuse(401, "sign in")
        try:
            body = await read_json(request)
        except TooBig:
            return refuse(413, "too big")
        it = items.get(body.get("id")) if isinstance(body, dict) else None
        if it is None:
            return refuse(404, "not found")
        try:
            lab = L.clean_label(body)
        except ValueError as e:
            return refuse(400, str(e))
        ms = body.get("ms")
        ms = int(ms) if isinstance(ms, (int, float)) and not isinstance(ms, bool) and 0 <= ms <= 3_600_000 else None
        await run_in_threadpool(store.add, L.record(it, lab, ms))
        if store.added % 100 == 0:
            await run_in_threadpool(L.backup, store.path)
        return {"ok": True, "done": done(it.split), "total": len(queues[it.split])}

    @app.get("/img/{iid}/{kind}")
    async def image(request: Request, iid: str, kind: str):
        if not signed_in(request):
            return refuse(401, "sign in")
        it = items.get(iid)
        path = it.images.get(kind) if it else None
        if path is None:
            return refuse(404, "not found")
        media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return FileResponse(path, media_type=media, headers={"Cache-Control": "private, max-age=600"})

    return app


def serve(host, port, *, tls=True, results=L.RESULTS, labels_dir=L.LABELS, config=None):
    import uvicorn
    config = Path(config or CONFIG)
    if not log.handlers:                         # sign-ins and wrong passwords show in the server window
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False
    app = create_app(results, labels_dir, tls=tls, config=config)
    opts = dict(host=host, port=port, server_header=False, proxy_headers=False, ws="none", lifespan="off",
                limit_concurrency=64, timeout_keep_alive=5, log_level="info")
    if tls:
        opts.update(ssl_certfile=str(config / "server.crt"), ssl_keyfile=str(config / "server.key"))
    uvicorn.run(app, **opts)
