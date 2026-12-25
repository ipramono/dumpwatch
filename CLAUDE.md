# DumpWatch: illegal dumping detector

Watches a Reolink Elite Floodlight WiFi camera pointed at an apartment building's dumpster. When someone leaves an
item next to the dumpster, it sends a phone alert (ntfy), plays a siren/voice warning, turns on
a floodlight, and saves a snapshot plus a video clip as evidence.

## Setup
- Camera (since 2026-12-01): Reolink Elite Floodlight WiFi (180°, main stream 4096x1536 H.265 at 6 fps, 3072 kbps (since 2026-12-08, was 4608x1728 at 10 fps; 3072 is the lowest bitrate offered; a resolution change needs a DumpWatch restart: the zone crop is fixed in pixels at start),
  RTSP + HTTPS on; HTTP, RTMP, ONVIF, FTP off). DumpWatch reads the SUB stream (1536x576 H.264, ~1 Mbps) since 2026-12-10 00:10: the camera's 2.4 GHz
  link is 1 bar / ~8 Mbps and the 3 Mbps main stream kept breaking (~3 reconnects/min); offline test on SD footage:
  bag drop caught at the same moment, no extra false alerts (day + 2 night clips). Back: camera.source .../h265Preview_01_main. Its own floodlight and siren can be driven via
  its local HTTPS API (not built; owner chose alerts only). Replaces the Wyze Cam v3 as the source.
- Site-specific details (building, domain, Wi-Fi, IPs, PC login, team) are in CLAUDE.local.md, which is
  not in git. Placeholders used here: <DOMAIN>, <PC_HOST> (user@host of the PC), <PC_USER>, <CAMERA_IP>.
- Production: the PC is at the building on Wi-Fi only. The camera's IP is not reserved in the
  router and changes when the Wi-Fi extender restarts (2026-12-09: 27 min without alerts). DumpWatch finds it
  itself (camera_find.py): after 60 s unreachable it searches the /24 for the camera's HTTPS certificate
  (fingerprint learned on each connect, camera_cert.sha256; the password is never sent while searching;
  ~10-15 s), replaces the old IP in config.yaml (old copy config.yaml.bak-ip<n>) and restarts itself; again
  every 2 min while unreachable. deploy/push.sh never copies config.yaml (the PC's copy may have been updated this way).
  No fixed IPs: a wrong static setting on the camera or PC would need a site visit. Changing the PC's Wi-Fi profile needs sudo.
- Team: an owner and a co-owner (docs/co-owner-setup.md). Both log in to the PC as <PC_USER> via
  Tailscale SSH. Shared decisions are kept in a SageOx team.
- The Wyze Cam v3 and Wyze Floodlight Pro are assumed unused from 2026-12-01 (owner undecided).
  The Floodlight Pro has no RTSP and no local API.

## Files
- dumpwatch.py: main program (camera input, YOLO detection, dumping logic, recording)
- camera_find.py: finds the camera again when its IP changes (see Setup)
- ai_check.py: AI second opinion on dumping alerts (watch-only) and the audit of past alerts
- alarms.py: ntfy push, siren/text-to-speech, floodlight (Kasa plug or webhook)
- dashboard/ (app.py, setup_web.py, templates/, static/): web page for owner, co-owner and property managers
  (status + live photo, events (card shows the why picture, normal look | at the alert, with a "Play video" link: the full clip, 15 s before + 45 s after the alert, so you see how it turned out; the
  quick phone clip of the seconds before until the full one is finished, ~45 s after the alert; since 12/24; snapshot when no why picture)
  with "Problem"/"No problem" answers (stored as real/false; was "Item left behind"/"Nothing there" until 12/18: a person going through the trash is a problem with nothing left behind), Sound siren, Pause/Resume, photo auto-refresh every 3 s (not video; stops after 5 min),
  one "Fix the dumpster & zone" page: tap the dumpster once, SAM (on the PC; ~15-20 s to study the photo, started
  when the page opens, with a progress bar; then <1 s per tap) outlines it and proposes the zone; tabs to
  adjust either, draw by hand, or keep; one Save for both; model unloaded after 10 min idle; "Get alerts on your phone" card (ntfy:
  Android Subscribe link, iPhone copy topic, computer QR to open the page on a phone): shows the topic to signed-in people only; when
  someone leaves, change alarms.push.topic and everyone re-subscribes from the card; change history on a separate /changes page, linked at the bottom; no Undo). Service `dumpwatch-dashboard` on 127.0.0.1:8090; Cloudflare Tunnel
  (cloudflared) publishes it at watch.<DOMAIN> behind Cloudflare Access (email one-time code); app.py also
  checks Access's signed token (config dashboard.access_team_domain / access_aud / emails). No roles: everyone on the
  list can do everything. Changes are backed up to setup-backups/ (20 newest kept; restore by hand with setup_web.restore if ever needed) and logged in dashboard_changes.jsonl.
  Local test: python -m dashboard.app --dev-user me --data <copy of the PC's files>
- setup_sam.py: --setup-dumpster: one click -> SAM 2.1 outlines the dumpster, then proposes the zone
  (ground around it). SAM runs only during setup.
- config.yaml: all settings, NOT in git (holds the camera password, ntfy topics, healthchecks URL);
  config.example.yaml is the same with placeholders. The real config.yaml lives on the PC (~/dumpwatch)
  and the owner's Mac; after changing config.example.yaml, make the same change in both real copies; zone.json (--setup-zone or --setup-dumpster) overrides zone.polygon;
  dumpster.json + dumpster_ref_*.png hold the dumpster outline and its looks (day, night = infrared, plus extra
  looks such as night_colour, added by hand; the check uses the best-matching one. 2026-12-04: colour-at-night
  with the lid propped open by a full load scored 0.42 vs day/night refs -> false "out of place"; 0.87 with night_colour)

## How detection works
1. The zone plus a margin is cropped from the frame and zoomed, so a far dumpster still has enough pixels.
2. YOLO (yolo11s, predict mode, not track; run by OpenVINO when detection.openvino, ~310 ms/frame on
   the PC vs ~800 with PyTorch) finds people, dogs/cats and vehicles. Their boxes are masked
   and stay masked for 2 s after the AI loses them.
3. `Fixtures`: detections that stay put (dumpster or bins misread as "truck", parked cars) count as
   scenery; people and animals never do. When a long-parked vehicle leaves, its spot is reset in the
   background. A parked vehicle's box growing >10% (door/trunk open) hides only the added part
   (2026-12-05 false alarm: tenant's pickup beside the dumpster opened its door into the zone, plus
   their dog); not for fixtures touching the dumpster outline, so items dumped against it still alert.
   Detections are remembered 60 s after they vanish (Fixtures.FORGET_S; was 5 s), so something seen on and off in
   one place becomes scenery after 30 s (2026-12-17: the blue bins read as "truck" every few seconds counted as a
   visitor for 3 h, blocking the "dumpster out of place" alert and the routine photo check). tests/check_fixtures_flicker.py.
4. Colour difference against a learned background, kept per pixel. A new region that stays still
   for persist_seconds and is at least min_object_size of the zone area means dumping.
   persist_seconds=5 (was 8; the owner mainly wants furniture/mattresses caught, quickly).
6. Phone: the alert (snapshot) goes out at once; a few seconds later a quick clip of the seconds
   before it (the drop), from the Recorder's time-based 'before' buffer. Clips are written at the
   measured frame rate (the PC does ~3 fps, not process_fps=8), so they play at real speed; the full clip's
   timing is set at the end to the real time it covers (the PC slows during an alert: it played ~13% fast
   until 12/24), and it is written as a hidden .<name>.mp4 until complete.
   No reliable Reolink app deep link exists; push.live_view_url is optional. push.dashboard_url: tapping any
   notification opens the dashboard (ntfy Click header; since 2026-12-08).
   Camera footage (CameraFootage): after a dumping or dumpster-out-of-place alert, the camera's own
   SD-card recordings (full quality, recording.camera_footage_minutes = 5 before to after, ~150 MB) are copied
   to events/camera/<time>_<kind>/, because the 64 GB card overwrites itself after ~4 days. Queued as
   .pending files (survive restarts), fetched once the 'after' part exists, overlapping alerts share one
   copy, download limited to 0.5 MB/s: faster downloads broke the live video over this Wi-Fi (2026-12-05).
   Not copied when the AI check called every alert in it broken video (2026-12-09: 1.6 GB in one night, all
   broken-video false alarms; the footage stays on the card ~4 days).
   The camera's Download command needs unencoded '/' in the file path (404 otherwise).
   Why picture: with each dumping alert, events/<time>_dumping_why.jpg shows the background DumpWatch compared
   against next to the picture at the alert (zoomed zone view, objects boxed with their texture score), so the
   cause of a false alarm is visible without replaying footage (2026-12-05: a dog and headlight glare learned
   into the background took hours of replays to find). Not listed as events on the dashboard.
   Investigate on the PC (nice -n 19), never copy footage to the Mac: the building's upload is ~30 KB/s.
7. Broken pictures (Wi-Fi loss leaves part of the frame white, patterned or smeared, sometimes for minutes;
   two false alarms on 2026-12-04) never reach detection. Source reads the camera with PyAV: after any
   decoder complaint, frames are skipped until a keyframe decodes without one (keyframes can arrive
   broken too). Backup: BrokenFrames picture check (8x8 blocks vs last good frame; lighting passes),
   plus colour-in-infrared: a grey (infrared) picture with any strongly coloured block is garbage
   (2026-12-05 00:38: purple blocks in a small part of the frame became the background -> false alarm).
   Broken 5 s -> reconnect; picture check finds no clean picture for 90 s -> new normal. Without PyAV,
   OpenCV reads the camera and only the picture check is used. Log hides the camera password.
9. AI second opinion (ai_check.py, config ai_check, watch-only since 2026-12-08): after each dumping alert, Claude
   (Sonnet 5.5 chosen by the owner, ~$0.015 per alert; Opus 5.5 ~$0.03) judges the why picture: dumping / not_dumping / unsure plus the cause
   (broken video, lighting, visitor, dumpster moved), plus what any person did (person: normal_use / service /
   going_through_trash / vandalism / dumping / unsure, a short person_note, and dumpster_full). For that, VisitPictures keeps a zone picture
   every 3 s while a person is seen (last 3 min); with each dumping alert 4 of them spread over the latest visit are
   saved as events/<name>_visit.jpg and sent as a second image (one picture can't tell a tenant from a scavenger;
   4 over the visit could, 12/12 study). Dashboard card: one "AI commentary" (index.js aiCommentary): what the person did, then the outcome
   (dumpster full, bags beside it / illegal dumping / vandalism / garbage pickup or building staff / suspicious: going through
   the trash / normal use / likely a false alarm: <cause>); outcomes that need a look in bold red, softer ones
   (dumpster full, not sure) in bold amber. Never blocks or delays an alert; the verdict is saved as
   events/<name>_ai.json, in events/ai_check.csv, and shown on the dashboard's event card, with one line above the
   events: "AI check agreed with your answer on X of Y marked alerts" (unsure counts as not agreeing). Purpose: compare with
   the people's answers (app.ai_agrees) before trusting it (the owner wants an automatic siren if it proves reliable). The API key
   is put in config.yaml by the owner. Audit past alerts on the PC: .venv/bin/python ai_check.py <event folders>
   (skips already-judged ones).
8. Photo check before every dumping alert (PhotoCheck): the camera's still photo (HTTPS API Snap, one
   complete JPEG, ~4 s) is compared with the video at the object's spot. Match -> alert; no match -> the
   video was broken, no alert, and the photo becomes the background. Person/animal at the spot in the
   photo, or no photo -> alert anyway (vehicles don't count since 2026-12-09: the dumpster/bins read as a "truck"
   in daylight let 13 broken-video alarms through). Live check 2026-12-04: photo and video same size, 367/368 spots match.
5. The background adapts slowly to daylight only when nobody is around. A large sudden change
   means a lighting change, and the background is reset. At night the camera flips between colour
   (its floodlight on) and infrared; in infrared the pickup mirror's shadow caused 9 false alarms on
   2026-12-04. So when the whole view differs from the background (median > 10), the background
   follows the picture while the switch settles: until it has held still for 4 s (max 30 s; moving people and
   vehicles don't count). 2026-12-06 14:59: two broken-video bursts 4 s apart looked like a lighting change and
   the fixed 4 s window ended on the second one, so garbage became the background (seen at once in the why
   picture). tests/check_glitch_burst.py.
   Visitors during the switch (since 2026-12-13; 12/11 21:38: floodlight came on as a tenant walked up, the tenant
   was copied into the background and the bare dumpster panel alerted when they stepped aside; an item put down
   during the switch would have been learned and missed): spots a person/vehicle covers while the background follows
   the picture stay unknown (Watcher.unknown; never photo-repaired, no confirmed copy saved while any exist). When
   the visitor steps off, a spot gets the photo-confirmed look of the same light mode if the rest of the zone matches
   it (median <= 10), else the picture as it is. tests/check_visitor_light.py.
   Background check by photo (since 2026-12-09; that night 11 of 13 alerts were garbage frozen into the background
   when the picture settled): right after settling, the camera photo (always whole) is fetched; wherever the
   background differs from it (never behind a visitor), the photo's look is taken. Dumping alerts wait for it
   (max Watcher.PHOTO_WAIT_S = 12 s per try). Photo differs in > 30% of the view (light changed again) or none came:
   a fresh photo 3 s later, 3 tries in all, then alert as before.
   Photo-confirmed background (since 2026-12-09 night: 7 of 7 evening alerts were garbage learned in later, when
   the photo check could not run): each successful photo check keeps a copy of the background (one for colour, one
   for infrared, Watcher.confirmed). Before a dumping alert, if the picture at the spot matches that copy
   (>= 85% of the spot within diff_threshold), nothing new is there: the background is repaired, no alert. A real
   item never matches the empty ground; no copy for the current light mode, or the light changed since -> alert as before.
   Routine photo check right at start and every 15 min (Watcher.CONFIRM_EVERY_S), only when no person/vehicle was
   seen for 60 s (so nothing just dropped is learned); holds no alerts, no retries; ~1.2 MB per photo.
   Dumpster "out of place" alerts are checked the same way (since 2026-12-09 23:39: a mostly white broken frame,
   accepted as normal after 90 s of broken video, read as "missing"): DumpsterCheck.assess() runs on the camera
   photo first; dumpster in place there -> no alert (log "No alert: the dumpster is in place in the camera photo").
   No photo, or no stored look for that light -> alert as before. Extra look dumpster_ref_night_lattice.png
   (2026-12-09: building light throws the lattice fence's shadow on its front; the old night look scored 0.35-0.39).
   Saved clips are re-compressed: broken-video events don't replay from them. min_object_size 0.02 (was 0.003).
   Known limit: dark items on dark ground at night (infrared) barely differ and can be missed.
   Shadows (Watcher.same_ground): before alerting, the ground's texture at the spot is compared with the
   background (gradient correlation, -1..1). A shadow keeps the asphalt's grain and stains (>= 0.5 = not an
   object; then the whole visible changed patch is learned, never pixels behind a visitor); an object covers
   them (~0). 2026-12-05: pickup's shadow leaving scored 0.72, pasted items <= 0.07. Fails safe: flat or noisy
   (night) ground scores low, so it alerts. Limit: see-through items (wire rack) may pass as ground.

## Status (prototype, not tuned)
- Tested only on one 20 s recording of a real incident (person leaves a red chair by the dumpster).
  It detected the chair about 5 s after the drop, with persist_seconds=5.
- The Fixtures filter was just added and is untested.
- Not yet tested: detection on the live Reolink stream (it opens fine, also from the PC), ntfy, Kasa/webhook,
  night video, rain, residents using the dumpster normally.
- The owner wants to settle the design and setup before tuning the AI further.

## Next steps
1. Create a venv, `pip install -r requirements.txt`, then confirm the RTSP stream opens.
2. `python dumpwatch.py --setup-zone`, then `--show` live, and test with a box placed in the zone.
3. `--test-alarms` (set the ntfy topic first).
4. Auto-start on login (launchd), set "prevent sleep", and set up remote access before moving to the building.

## Deploy (Ubuntu PC)
- deploy/dashboard-install.sh [TUNNEL_TOKEN] (sudo, on the PC): dashboard service + cloudflared (+ tunnel)
- deploy/push.sh [user@host] (default $DUMPWATCH_HOST): rsync the program (not events, logs, .venv, SAM model, nor the zone/dumpster
  files: the PC owns those) to ~/dumpwatch
- deploy/remote-setup.sh [dumpster|zone] [user@host] (default $DUMPWATCH_HOST): setup from the Mac while the PC runs. SSH tunnel through the PC to
  the camera (RTSP 554 -> 18554, HTTPS 443 -> 18443), runs --setup-* on the Mac, copies results to the PC
  (old ones in setup-backups/), restarts the service (sudo password). Tested over a phone hotspot.
- deploy/install.sh (on the PC): uv Python 3.12 venv, CPU PyTorch, self-checks, systemd service
  `dumpwatch` (enabled, not started), sleep disabled. Logs: journalctl -u dumpwatch -f
- deploy/sudo-rule.sh (run once with sudo): <PC_USER> may `sudo systemctl restart|start|stop dumpwatch` without
  a password (/etc/sudoers.d/dumpwatch); other sudo still asks
- deploy/wifi-check.py [--minutes 30]: on the PC; pauses DumpWatch, measures camera video (fps, freezes,
  reconnects, decode errors), pings camera/router/internet, PC + camera Wi-Fi signal, upload (phone summary)
- health.ping_url (healthchecks.io) = dead-man's switch for the PC itself; startup_notice on each start
- PC = Getorli GT101 mini PC (Ryzen 5 3500U, 8 GB, no NVIDIA), Ubuntu 26.04.1, reached over Tailscale (<PC_HOST>).
  Its BIOS only boots \EFI\Microsoft\Boot\bootmgfw.efi: Ubuntu's shim/grub/mm are copied there, and
  deploy/efi-boot-hook.sh (run once with sudo) re-copies them after every apt run. "RDRAND is not reliable" at boot is harmless.
- Never run DumpWatch on the Mac and the PC at once (double alerts, both answer phone buttons)

## Commands
python dumpwatch.py --setup-zone | --setup-dumpster | --show | --test-alarms
python dumpwatch.py --source clip.mp4 --debug-video out.mp4   # offline test, alarms off
python tests/check_dumpster.py   # dumpster in-place/moved/missing logic on made-up pictures
python tests/check_zone_follow.py   # real watch loop on a made-up video: dumpster moved/left/returned, zone follows
python tests/check_media.py   # clip/snapshot/phone-photo checks at full camera size; run after media changes
python tests/check_photo_check.py   # photo check before alerts: real objects alert, broken video does not
python tests/check_broken_frames.py   # broken-picture safeguard (half-white frames after lost Wi-Fi packets)
python tests/check_car_door.py   # parked car's open door and a dog are not dumping; items on the dumpster still are
python tests/check_shadow.py   # shadows coming/going are not dumping; plain, textured and dark items still are
python tests/check_glitch_burst.py   # broken-video bursts are never learned as the background
python tests/check_camera_find.py   # camera found at a new IP by its certificate, config updated, restart
python tests/check_visitor_light.py   # a visitor there while the floodlight switches is never learned; items they leave still alert
python tests/check_fixtures_flicker.py   # things the AI sees on and off in one place become scenery; cars driving through stay visitors
