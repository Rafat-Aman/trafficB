# Labelling number plates (laptop or phone)

A small private web page for typing or checking the number plates the field test harvested. The answers become the
test set and the training data for the next plate OCR. Code: `tools/label_plates.py`,
`surveillance/fieldtest/labelling.py` (what is shown, the split, storage), `surveillance/fieldtest/label_server.py`
(the web server and its security), `surveillance/fieldtest/label_web/` (the page).

## The split (by road, chosen once on 2026-11-27)

| Set | Road (video) | Direction | Plates to label |
|---|---|---|---|
| **Test** (blind) | v1 = `20261116_141252.mp4` | incoming | 675 |
| **Validation** (blind) | v2 = `20261116_143408.mp4` | outgoing | 1,152 |
| **Train** (check the model) | `20261106_103754.mp4` + `20261106_111532.mp4` | one each way | 2,724 |

Rule: the smallest incoming road is test, the smallest outgoing road is validation, the rest is training. Only plates
60-400 px wide on tracks that are one vehicle are shown; wider "plates" were bus name boards and roofs. A road never
moves between sets once labelling has started (the tool refuses to re-split when labels exist). The split is saved in
`Dataset02/labels/split.json`.

- **Test and Validation are blind:** the model's reading is hidden, so the truth doesn't copy its mistakes. Label
  the test road first (300-400 plates is enough), then validation.
- **Train:** the team model's reading is filled in. Fix whatever is wrong, then Save.

## First time (on the laptop)

```bash
.venv/bin/python tools/label_plates.py setup
```

This prints a generated password **once**: save it in your phone's password manager. To type your own instead (14+
characters), use `setup --choose-password`. Only a hash is stored, in `~/.config/dhaka-traffic/label/`.

It also makes an HTTPS certificate for `localhost`, `127.0.0.1` and the laptop's Wi-Fi address, and prints the
fingerprint of a private CA (certificate authority). The CA's private key is thrown away right after signing, so it
can never sign anything else.

## Labelling

```bash
.venv/bin/python tools/label_plates.py serve          # https://localhost:8443 on the laptop
.venv/bin/python tools/label_plates.py status         # how many are done
```

The server window shows every sign-in and every wrong password, with the address it came from. Stop it with Ctrl+C.
Every answer is on disk the moment Save is tapped.

### Phone on the home Wi-Fi

1. Run `hostname -I` on the laptop. The first address (e.g. `192.168.0.x`) is the laptop on your Wi-Fi.
2. **Install the CA on the phone once**, so the phone trusts the page and you don't learn to click through warnings.
   On the home Wi-Fi, open `https://<laptop address>:8443/ca.crt`, accept the one-time warning, and download it.
   You can also copy `~/.config/dhaka-traffic/label/ca.crt` over by USB.
   - **Android:** Settings → Security (& privacy) → More security settings → Encryption & credentials → Install a
     certificate → **CA certificate** → pick the file. On Samsung: Other security settings → Install from device
     storage.
   - **iPhone:** after downloading, go to Settings → Profile Downloaded → Install. Then Settings → General → About →
     Certificate Trust Settings → turn on "Plate labeller private CA".
3. Open `https://<laptop address>:8443` and sign in.

If you make a new certificate (`setup --new-cert`, or `setup --host ...`), install the new CA on the phone again.

### Phone outside the home Wi-Fi

**First check whether port forwarding can work at all.**
1. Open the router page (`http://192.168.0.1`) → Status → WAN/Internet IP.
2. Compare it with the address the internet sees: run `curl https://api.ipify.org` on the laptop.

If they differ, or the router's WAN IP starts with `10.`, `100.64`-`100.127`, `172.16`-`172.31` or `192.168.`, the
ISP shares one public address among many customers (CGNAT). Then **port forwarding cannot reach you**: use option A,
or ask the ISP for a "real IP" (usually a paid add-on).

**Option A (recommended): Tailscale.** Free for personal use. No port is opened to the internet: only your own
signed-in devices can reach the page. It works behind CGNAT, and the phone gets a normal, trusted HTTPS address.
1. Laptop: install Tailscale (https://tailscale.com/download/linux), then `sudo tailscale up` and sign in.
2. Phone: install the Tailscale app and sign in with the same account.
3. Laptop: start the page without its own TLS, on this computer only:
   `.venv/bin/python tools/label_plates.py serve --plain`
   (this is HTTP on 127.0.0.1:8080; the tool refuses `--plain` on any other address).
4. Laptop, in a second terminal: `sudo tailscale serve --bg 8080`. It prints an address like
   `https://<laptop-name>.<tailnet>.ts.net`. Open that on the phone.
   If the command's syntax differs in your version, see `tailscale serve --help`. Turn it off with
   `sudo tailscale serve reset`.

**Option B: port forwarding** (only if the router's WAN IP is your public IP).
1. Router → DHCP → Address Reservation: give the laptop's Wi-Fi MAC (`cat /sys/class/net/wlo1/address`) a fixed
   address, the one `hostname -I` shows.
2. Router → Forwarding / Virtual Servers: external port `48443` → laptop address, internal port `8443`, TCP only.
   Do not use DMZ.
3. Put the public address in the certificate: `.venv/bin/python tools/label_plates.py setup --host <public IP>`. If
   the router offers DDNS, use that name instead: it survives the ISP changing your IP. Then install the new CA on
   the phone again.
4. On mobile data, open `https://<public IP or DDNS name>:48443`.
5. **Turn the forwarding rule off when you aren't labelling.** Anyone on the internet can reach the login page while
   it's on.

## What protects the page

- HTTPS only (TLS 1.2+). The server refuses to listen beyond the laptop without TLS.
- Password: generated (about 99 bits) or 14+ characters, and stored only as a scrypt hash.
- Login limits: 5 wrong passwords from one address → wait 15 min; 30 from everyone → login closed for an hour.
  Restart the server to clear this.
- Session cookie: HttpOnly, Secure, SameSite=Strict. Sessions end after 8 h idle or 3 days; restarting the server
  signs everyone out.
- What the page can reach: only the plate images and the label file. It never takes a file path from the browser,
  has no file browsing and no API docs, and sends strict security headers (CSP, no framing, no referrer).
- Think the password leaked? `setup --new-password`, then restart the server.

## Your labels: backups and privacy

- Answers: `Dataset02/labels/plates.jsonl`, one line per answer; the newest answer for a plate counts. Copies go
  into `Dataset02/labels/backups/` at every start and every 100 labels (the last 30 are kept).
- **Commit the answers after each session** (decided 2026-11-28; the GitHub repo is private):
  `git add Dataset02/labels/plates.jsonl Dataset02/labels/split.json && git commit -m "Plate labels: <what you did>"`,
  then push. Only these two files can be committed: the videos, plate pictures, backups and evaluation files under
  `Dataset02/` stay git-ignored. The team's last annotated dataset was lost, so also keep a copy outside git.
- Plate numbers identify vehicle owners. **The repo must stay private** while they are in its history: before it is
  ever made public (a paper's code release, a showcase), the labels have to be removed from the whole history, not
  just the latest commit. The plate pictures go to Kaggle only as a private dataset.
  `Dataset02/` is on the NTFS data drive, where file permissions don't apply, so anyone using the laptop can read it.

## Labelling rules (also under "How to label" on the page)

- Label what the **Real frame** shows. Stacked and Sharpened are aids only.
- Save a number only if you are sure of **all six digits**. Otherwise tap **Can't read**. Never guess.
- Digits clear but the district or letter isn't: pick **Can't tell** for that field and save.
- Sign board, window, blank or cut-off plate: **Not a plate**.
- Letter pairs: you tap the letter itself, and the page saves the team model's name for it.
  - Those names follow the BLPD dataset v4 was built from, not a capitals rule: `Ta` ট, `Da` ড, `DA` দ, `Tha` থ,
    `THA` ঠ, `DHA` ঢ. The two left over are `TA` ত and `Dha` ধ.
  - Checked on 2026-11-28 against BLPD's letter pictures, v4's reads of them, and v4's reads on our roads (trucks'
    ট is `Ta`, CNGs' থ is `Tha`).
  - The table of 2026-11-27 had `Ta`/`TA` and `Da`/`DA` swapped; no saved label used them.
  - The model's plate text upper-cases the letter, so for these pairs the page asks you to choose.

## Fixing labels after a review (2026-11-29)

Labels are fixed without the labelling server (stop it first), so the file has one writer:
- `tools/review_plate_mistakes.py check <v4 json>,<v5 json> ...` builds a blind check page of every readable plate
  where a model disagrees with the label. The choices (the old label and the models' readings) are unmarked and in
  a fixed random order. Repeats of one vehicle are one card.
- `tools/fix_plate_labels.py apply <answers.json> --reason "..."` shows what it would change; add `--write` to
  apply it. Each fix is a new line (mode "review", with the reason); the old answer stays in the file as history,
  and a backup is made first.
- Then `tools/eval_plate_ocr.py --rescore <per-plate json> --relabel` scores the saved readings again (the first
  scores are kept as `*_before_fixes`).

Fixing labels on the test road is allowed, because nothing is chosen from it and both models are scored again
against the same labels.

**Repeats.** The tracker sometimes splits one vehicle into several tracks, and each track was a separate card:
on the validation road 713 readable tracks are only 253 vehicles. Scores now count each vehicle once
(`surveillance/fieldtest/ocr_eval.py`, `per_vehicle`). Before labelling a new road, group its tracks by vehicle.
