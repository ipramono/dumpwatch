# Co-owner setup (for the co-owner, and the co-owner's Claude)

DumpWatch is run by two people: an owner and a co-owner. This page gets a second person from
zero to working on it. Read CLAUDE.md first; it explains the system.

Placeholders: `<OWNER>/dumpwatch` is the GitHub repo, `<PC_HOST>` is the PC's `user@tailscale-ip`,
`<DOMAIN>` the dashboard's domain. The owner keeps the real values in CLAUDE.local.md and
docs/co-owner-setup.local.md (not in git) and sends them to you privately.

## What you get
- **GitHub**: the code, repo `<OWNER>/dumpwatch` (write access).
- **Tailscale**: a network link to the DumpWatch PC (`<PC_HOST>`) from anywhere.
- **SageOx** team: the project's decisions, open questions and session summaries.
  Your Claude reads it, so it knows what was decided before you joined.

## 1. Accept the invites (the owner sends them)
1. GitHub: accept the invite to `<OWNER>/dumpwatch` (email or github.com/notifications).
2. Tailscale: accept the invite to the owner's tailnet. Install Tailscale on your computer and sign in.
3. SageOx: accept the team invite, then connect SageOx to your Claude
   (claude.ai > Settings > Connectors). Test: ask your Claude "what is the status of DumpWatch?"

## 2. Check you can reach the PC
Tip: `export DUMPWATCH_HOST=<PC_HOST>` once; the deploy scripts use it.
```
ssh <PC_HOST> 'uptime; systemctl is-active dumpwatch'
```
No password or SSH key is asked: Tailscale checks who you are. If it is refused, tell the owner
(the tailnet access rule is missing). You log in as the PC's user on purpose: the deploy scripts
and the service all live under that account. Tailscale still logs who connected.

## 3. Get the code and the real settings
Needs git, the GitHub CLI (`gh`), and Python 3.12 (macOS or Linux; the scripts are bash).
```
gh repo clone <OWNER>/dumpwatch && cd dumpwatch
scp <PC_HOST>:dumpwatch/config.yaml .          # real settings, with the secrets
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
`config.yaml` is **never committed**: it holds the camera password, the ntfy topics (anyone
who knows a topic can read the alerts or sound the siren) and the healthchecks.io link.
`config.example.yaml` is the same file with placeholders; if you add or rename a setting,
change config.example.yaml in git and the real config.yaml on the PC.

The AI models (yolo11s.pt, and sam2.1_b.pt for --setup-dumpster) download themselves on first use.

## 4. Daily use
- Dashboard (phone or computer): https://watch.<DOMAIN> (sign in with your email; code by email)
- Phone alerts: on the dashboard, open "📱 Get alerts on your phone". If someone who knows the
  alerts topic leaves, change `alarms.push.topic` in config.yaml (PC and Mac), restart both services, and
  have everyone subscribe again from that card.
- Live log: `ssh <PC_HOST> 'journalctl -u dumpwatch -f'`
- Start / stop / restart (no password needed):
  `ssh <PC_HOST> 'sudo systemctl restart dumpwatch'`
- Re-draw the watch area or re-mark the dumpster (opens picture windows on YOUR computer):
  `bash deploy/remote-setup.sh zone` or `bash deploy/remote-setup.sh dumpster`
- Offline test on a video, alarms off: `python dumpwatch.py --source clip.mp4 --debug-video out.mp4`
- Wi-Fi/video quality check on the PC: `ssh <PC_HOST> 'cd dumpwatch && .venv/bin/python deploy/wifi-check.py --minutes 30'`

## 5. Rules for two people
1. **One deployer at a time.** `deploy/push.sh <PC_HOST>` copies YOUR working folder over
   the PC's code. Only push from an up-to-date, committed `main`:
   `git pull && git status` (clean) first; tell the other person when you deploy.
2. Commit and push to GitHub before deploying, so the PC always runs code that is in git.
3. Never run DumpWatch on your own computer against the live camera while the PC runs it
   (double alerts, and both answer the phone's "Sound siren" button).
4. Changes to setup files (zone.json, dumpster.json, reference pictures) belong to the PC:
   make them with deploy/remote-setup.sh, which keeps backups in ~/dumpwatch/setup-backups/.
5. Don't put secrets in git, SageOx, or chat messages others can read.
6. After a session that decided something, save a short summary to the SageOx team
   (Decisions / Open questions / Action items), so the other person's Claude knows.

## Good first prompt for your Claude
"Read CLAUDE.md and docs/co-owner-setup.md, check our SageOx team for recent
decisions, then check the DumpWatch PC over SSH (service state, last 50 log lines, camera
reachable) and tell me where things stand."
