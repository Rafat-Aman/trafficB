#!/usr/bin/env python3
"""Plate labelling page: label the field test's number plates from a laptop or a phone. See docs/LABELLING.md.

    .venv/bin/python tools/label_plates.py split                    # once: choose test / val / train roads
    .venv/bin/python tools/label_plates.py setup [--host NAME_OR_IP ...] [--choose-password] [--new-password] [--new-cert]
    .venv/bin/python tools/label_plates.py serve [--port 8443] [--bind 0.0.0.0]
    .venv/bin/python tools/label_plates.py serve --plain [--port 8080]   # HTTP on 127.0.0.1 only, behind Tailscale serve
    .venv/bin/python tools/label_plates.py status

Labels go to Dataset02/labels/plates.jsonl (git-ignored; backups in Dataset02/labels/backups/). The password hash and
the TLS files live in ~/.config/dhaka-traffic/label/, never in the repo.
"""
import argparse
import getpass
import ipaddress
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import label_server as S  # noqa: E402
from surveillance.fieldtest import labelling as L  # noqa: E402


def is_loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def print_split(data):
    print(f"Split (made {data['created']}; plates {data['min_width_px']:g}-{data.get('max_width_px', L.MAX_WIDTH):g} px "
          "wide on tracks that are one vehicle):")
    for v, info in sorted(data["videos"].items(), key=lambda kv: L.SPLITS.index(kv[1]["split"])):
        print(f"  {info['split']:<6} {v:<16} {info['file']:<22} {info['direction']:<9} {info['plates']:>5} plates")


def cmd_split(a):
    path = a.labels / "split.json"
    if path.exists() and not a.resplit:
        print_split(L.load_split(path))
        return
    if path.exists() and L.LabelStore(a.labels / "plates.jsonl", repair=False).latest:
        sys.exit("Labels already exist: the split can no longer change (a road must never move between sets).")
    videos = L.survey(a.results, a.videos, a.min_width, a.max_width)
    print_split(L.save_split(path, videos, L.choose_split(videos), a.min_width, a.max_width))
    print(f"Saved {path}")


def cmd_setup(a):
    if not (a.labels / "split.json").exists():
        cmd_split(a)
    if S.load_auth() is None or a.new_password or a.choose_password:
        if a.choose_password:
            pw = getpass.getpass("New password (at least 14 characters): ")
            if len(pw) < 14:
                sys.exit("Too short: use at least 14 characters.")
            if getpass.getpass("Again: ") != pw:
                sys.exit("The two passwords differ.")
        else:
            pw = S.new_password()
        S.save_auth(S.hash_password(pw))
        print("\nPassword saved (only its hash is stored, in ~/.config/dhaka-traffic/label/auth.json).")
        if not a.choose_password:
            print(f"\n    Your password:  {pw}\n")
            print("    Shown only now. Save it in your phone's password manager. Lost it? setup --new-password")
    else:
        print("Password: already set (setup --new-password makes a new one).")

    hosts = ["localhost", "127.0.0.1"] + ([S.lan_ip()] if S.lan_ip() else []) + list(a.host or [])
    info = S.cert_info()
    missing = [h for h in hosts if not info or h not in info["hosts"]]
    if info is None or a.new_cert or missing or not (S.CONFIG / "server.crt").exists():
        if info and not a.new_cert and missing:
            hosts = list(dict.fromkeys(info["hosts"] + hosts))
        fp = S.make_certs(hosts)
        print(f"\nNew HTTPS certificate for: {', '.join(hosts)}")
        print(f"Private CA fingerprint (SHA-256): {fp}")
        print("Install the CA on your phone again (docs/LABELLING.md, 'Phone'): the old one no longer matches.")
    else:
        print(f"Certificate: already covers {', '.join(info['hosts'])} (valid until {info['valid_until']}).")
    print("\nNext:  .venv/bin/python tools/label_plates.py serve")


def cmd_serve(a):
    tls = not a.plain
    bind = a.bind or ("127.0.0.1" if a.plain else "0.0.0.0")
    if a.plain and not is_loopback(bind):
        sys.exit("--plain has no HTTPS, so it only listens on this computer (127.0.0.1). For other devices use HTTPS "
                 "(drop --plain) or put it behind 'tailscale serve'.")
    if S.load_auth() is None:
        sys.exit("No password yet: run  .venv/bin/python tools/label_plates.py setup")
    if tls and not (S.CONFIG / "server.crt").exists():
        sys.exit("No certificate yet: run  .venv/bin/python tools/label_plates.py setup")
    port = a.port or (8080 if a.plain else 8443)
    scheme = "https" if tls else "http"
    print(f"\nPlate labelling on {scheme}://localhost:{port}")
    if tls:
        info = S.cert_info() or {}
        for h in info.get("hosts", []):
            if h not in ("localhost", "127.0.0.1"):
                print(f"   also {scheme}://{h}:{port}  (or the port your router forwards)")
        print(f"   CA fingerprint {info.get('ca_sha256', '?')}")
    else:
        print("   HTTP on this computer only: reach it from the phone through 'tailscale serve' (docs/LABELLING.md)")
    print("   Stop with Ctrl+C. Labels are saved the moment you tap Save.\n")
    S.serve(bind, port, tls=tls, results=a.results, labels_dir=a.labels)


def cmd_status(a):
    split_info = L.load_split(a.labels / "split.json")
    print_split(split_info)
    items = L.build_items(a.results, split_info)
    queues = {s: L.order(items, s) for s in L.SPLITS}
    store = L.LabelStore(a.labels / "plates.jsonl", repair=False)
    print("\nLabels:")
    for split, s in L.summary(items, queues, store).items():
        extra = f", digits differ from the model on {s['digits_differ_from_v4']}" if split == "train" else ""
        print(f"  {split:<6} {s['done']:>5} / {s['total']:<5}  ok {s['ok']}, can't read {s['unreadable']}, "
              f"not a plate {s['not_plate']}{extra}")
    if store.bad_lines:
        print(f"  ({store.bad_lines} damaged line(s) in {store.path} were skipped)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=L.RESULTS, help="field-test results folder")
    p.add_argument("--labels", type=Path, default=L.LABELS, help="where split.json and plates.jsonl live")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("split", help="choose which road is test, val and train (once)")
    sp.add_argument("--videos", nargs="+", default=L.DEFAULT_VIDEOS)
    sp.add_argument("--min-width", type=float, default=L.MIN_WIDTH)
    sp.add_argument("--max-width", type=float, default=L.MAX_WIDTH)
    sp.add_argument("--resplit", action="store_true", help="choose again (refused once labels exist)")
    st = sub.add_parser("setup", help="password and HTTPS certificate")
    st.add_argument("--host", action="append", help="extra name or IP the phone will use (public IP, DDNS name)")
    st.add_argument("--new-password", action="store_true")
    st.add_argument("--choose-password", action="store_true", help="type your own instead of a generated one")
    st.add_argument("--new-cert", action="store_true")
    st.set_defaults(videos=L.DEFAULT_VIDEOS, min_width=L.MIN_WIDTH, max_width=L.MAX_WIDTH, resplit=False)
    sv = sub.add_parser("serve", help="run the page")
    sv.add_argument("--port", type=int)
    sv.add_argument("--bind", help="address to listen on (default 0.0.0.0, or 127.0.0.1 with --plain)")
    sv.add_argument("--plain", action="store_true", help="HTTP on 127.0.0.1 only, for 'tailscale serve'")
    sub.add_parser("status", help="how many plates are labelled")
    a = p.parse_args(argv)
    {"split": cmd_split, "setup": cmd_setup, "serve": cmd_serve, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
