#!/usr/bin/env bash
# Commit, push to GitHub and update the live site (trafficbd.me) in one go. Run ON YOUR LAPTOP from the release folder:
#
#   ./deploy/ship.sh                 asks for a commit message, commits everything changed, pushes, deploys
#   ./deploy/ship.sh --deploy-only   no commit: pushes what is already committed and deploys it
#
# It deploys exactly the commit it pushed (a clean copy of it, not the working folder), so files you have not
# committed never reach the server. It only adds and updates files there, never deletes, so the server's own files
# (.venv, ONNX exports, data) are safe. It works on the release branch only (ui-redesign), so work on other branches
# (helmet-v2 and the like) cannot go live by accident.
#
# Server: DEPLOY_HOST (default azureuser@dhakatraffic.centralindia.cloudapp.azure.com).
set -euo pipefail

RELEASE_BRANCH="${RELEASE_BRANCH:-ui-redesign}"
HOST="${DEPLOY_HOST:-azureuser@dhakatraffic.centralindia.cloudapp.azure.com}"
SITE="${DEPLOY_SITE:-https://trafficbd.me}"
DEPLOY_ONLY=0
[[ "${1:-}" == "--deploy-only" ]] && DEPLOY_ONLY=1

cd "$(git rev-parse --show-toplevel)"
say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
fail() { printf '\n\033[31mStopped: %s\033[0m\n' "$*" >&2; exit 1; }
ask_yes() { local a; read -r -p "$1 [y/N] " a; [[ "$a" =~ ^[Yy] ]]; }

# 1. Right branch, up to date with GitHub
branch=$(git rev-parse --abbrev-ref HEAD)
[[ "$branch" == "$RELEASE_BRANCH" ]] || fail "this folder is on '$branch'. The live site is built from '$RELEASE_BRANCH' only."
say "Getting the latest '$RELEASE_BRANCH' from GitHub"
git fetch origin "$RELEASE_BRANCH"
if ! git merge-base --is-ancestor "origin/$RELEASE_BRANCH" HEAD; then
    git pull --rebase --autostash origin "$RELEASE_BRANCH" || fail "could not bring in GitHub's changes. Sort out the conflict, then run again."
fi

# 2. Commit
if [[ $DEPLOY_ONLY == 0 ]]; then
    if [[ -z "$(git status --porcelain)" ]]; then
        echo "Nothing new to commit."
    else
        say "Changes to commit"
        git add -A
        git status --short
        # never commit keys or passwords
        bad=$(git diff --cached --name-only | grep -Ei '(^|/)(mapAPI|API|ADMIN_PASSWORD|\.env[^/]*|.*\.pem|.*\.key|credentials[^/]*|id_rsa[^/]*)$' || true)
        if [[ -n "$bad" ]]; then
            git reset -q
            fail "these look like secret files, nothing was committed:
$bad"
        fi
        # quick syntax check of the changed Python and JavaScript files
        while IFS= read -r f; do
            [[ -f "$f" ]] || continue
            case "$f" in
                *.py) python3 -m py_compile "$f" 2>&1 || { git reset -q; fail "syntax error in $f"; } ;;
                *.js) if command -v node >/dev/null; then node --check "$f" 2>&1 || { git reset -q; fail "syntax error in $f"; }; fi ;;
            esac
        done < <(git diff --cached --name-only --diff-filter=AM)
        echo
        read -r -p "Commit message (empty to cancel): " msg
        [[ -n "${msg// }" ]] || { git reset -q; fail "no message, nothing was committed."; }
        git commit -q -m "$msg"
        echo "Committed $(git log --oneline -1)"
    fi
fi

# 3. Push
if [[ "$(git rev-parse HEAD)" != "$(git rev-parse "origin/$RELEASE_BRANCH")" ]]; then
    say "Pushing to GitHub"
    git push origin "HEAD:refs/heads/$RELEASE_BRANCH"
else
    echo "GitHub already has $(git log --oneline -1)."
fi
commit=$(git rev-parse --short HEAD)

# 4. Copy the pushed commit to the server (same exclusions as deploy/push.sh; adds and updates only)
say "Updating the live server ($HOST) to $commit"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive HEAD | tar -x -C "$tmp"
rsync -rlptz --checksum --chmod=D755,F644 --out-format='  updated %n' \
    --exclude=/.vscode/ --exclude=/.idea/ --exclude=/.claude/ --exclude=/data/ --exclude=/videos/ --exclude=/runs/ \
    --exclude=/vendor/ --exclude=/API --exclude=/mapAPI --exclude=/Dataset02/ --exclude=/dataset11december/ \
    --exclude=/publications/ --exclude='*.zip' --exclude='*.tar' --exclude='*.mlpackage/' \
    --exclude='/models/vlm/*.gguf' --exclude='*.mp4' --exclude='*.avi' --exclude='*.mov' --exclude='*.mkv' \
    --exclude='*.webm' --exclude=.env --exclude=/ADMIN_PASSWORD \
    "$tmp/" "$HOST:dhaka-traffic/"

# 5. Restart and check it answers
ssh "$HOST" "COMMIT=$commit bash -s" <<'REMOTE'
set -euo pipefail
cd ~/dhaka-traffic
chmod +x start.sh tools/*.sh deploy/*.sh 2>/dev/null || true
echo "$COMMIT" > .deployed_commit
.venv/bin/pip install -q -r requirements.txt
sudo -n systemctl restart dhaka-traffic
if [ -f /etc/systemd/system/dhaka-traffic-corridor.service ]; then
    sudo -n systemctl start --no-block dhaka-traffic-corridor
fi
echo "  restarted, waiting for the dashboard to answer..."
for i in $(seq 1 60); do
    if curl -fs -o /dev/null --max-time 5 http://127.0.0.1:8000/; then echo "  dashboard is up"; exit 0; fi
    sleep 2
done
echo "  the dashboard did not answer within 2 minutes. Last log lines:"
sudo -n journalctl -u dhaka-traffic -n 30 --no-pager
exit 1
REMOTE

code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 "$SITE/" || true)
[[ "$code" == 200 ]] || fail "$SITE answered $code."
say "Done: $commit is on GitHub and live at $SITE"
