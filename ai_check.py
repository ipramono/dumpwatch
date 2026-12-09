"""AI second opinion on dumping alerts (watch-only): Claude looks at the "why it alerted" picture and says
whether a new item was really left. It never blocks, delays or changes an alert; its verdict is saved
next to the event (<name>_ai.json) and in events/ai_check.csv, so it can be compared with the Real/False
labels before anyone trusts it (e.g. for an automatic siren).

Live: DumpWatch calls AICheck.request() after each dumping alert (config ai_check.enabled).
Audit past alerts (on the PC, costs money: about $0.015 per alert with Sonnet 5.5):
    .venv/bin/python ai_check.py events/archive-false-2026-12-06 events/archive-2026-12-08-unreviewed events
Already-judged alerts (an existing _ai.json) are skipped, so re-running is free.
"""
import base64
import csv
import datetime as dt
import json
import logging
import sys
import threading
import time
from pathlib import Path

import cv2

log = logging.getLogger("dumpwatch")

PROMPT = """You are checking an alert from a camera that watches an apartment building's dumpster for illegal \
dumping (people leaving furniture, mattresses, bags, boxes, appliances or other items next to the dumpster).

The picture has two halves of the same zoomed view of the dumpster area:
- LEFT: the background, i.e. what the detector remembered as normal.
- RIGHT: the picture at the moment of the alert.
Red boxes mark the regions the detector thinks changed and stayed changed (the number on a box is a \
texture score: near 0 means the ground's texture is covered, near 1 means it is the same ground). The yellow \
line is the watched zone. At night the camera may be in infrared (greyscale) or lit by its floodlight.

Known causes of false alarms here:
- broken video from weak Wi-Fi, in EITHER half: smeared or washed-out areas, blocky or coloured patches, \
stripes, parts of the picture shifted or repeated. If the left half is broken and the right is clean, the \
"change" is just the broken background.
- shadows, headlights, the floodlight switching, reflections on wet ground
- people, animals or vehicles that are just passing or parked (a car door opening, a pickup next to the zone)
- the dumpster itself or its lid moving, or the residents' bins being moved

Real dumping: an item on the ground (or leaning on the dumpster or bins) in the RIGHT half, inside or touching \
a red box, that is not in the LEFT half.

Decide whether this alert shows real dumping. Be strict: answer "dumping" only if you can see the item."""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["dumping", "not_dumping", "unsure"]},
        "cause": {"type": "string", "enum": ["dumped_item", "broken_video", "lighting_or_shadow",
                                             "person_animal_or_vehicle", "dumpster_or_bins_moved", "other"]},
        "item": {"type": "string", "description": "what was left, e.g. 'mattress', or '' if nothing"},
        "reason": {"type": "string", "description": "one short sentence"},
    },
    "required": ["verdict", "cause", "item", "reason"],
    "additionalProperties": False,
}

CSV_HEAD = ["time", "event", "model", "verdict", "cause", "item", "reason", "seconds", "input_tokens", "output_tokens"]


class AICheck:
    def __init__(self, cfg: dict, events_dir: Path):
        import anthropic
        self.model = cfg.get("model", "claude-opus-5-5")
        self.events_dir = Path(events_dir)
        # the key lives only in config.yaml (never in git); without one the SDK uses ANTHROPIC_API_KEY
        self.client = anthropic.Anthropic(api_key=cfg.get("api_key") or None, timeout=120.0)
        self.anthropic = anthropic

    def judge(self, why_jpg: Path) -> dict:
        img = cv2.imread(str(why_jpg))
        if img is None:
            raise ValueError(f"cannot read {why_jpg}")
        if img.shape[1] > 1600:                                   # keep the upload small (~30 KB/s uplink)
            img = cv2.resize(img, None, fx=1600 / img.shape[1], fy=1600 / img.shape[1], interpolation=cv2.INTER_AREA)
        data = base64.standard_b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
        t0 = time.time()
        r = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",            # if the model declines, the API retries on a fallback model
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                {"type": "text", "text": PROMPT},
            ]}],
        )
        if r.stop_reason == "refusal":
            out = {"verdict": "unsure", "cause": "other", "item": "", "reason": "model declined"}
        else:
            out = json.loads(next(b.text for b in r.content if b.type == "text"))
        out.update(model=r.model, seconds=round(time.time() - t0, 1),
                   input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens)
        return out

    def judge_event(self, name: str, folder: Path = None) -> dict:
        """name like 20261208-190135_dumping; saves <name>_ai.json and a row in events/ai_check.csv."""
        folder = Path(folder or self.events_dir)
        out = self.judge(folder / f"{name}_why.jpg")
        (folder / f"{name}_ai.json").write_text(json.dumps(out, indent=1))
        path = self.events_dir / "ai_check.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(CSV_HEAD)
            w.writerow([dt.datetime.now().isoformat(timespec="seconds"), name] + [out.get(k, "") for k in CSV_HEAD[2:]])
        return out

    def request(self, name: str):
        """Live use: judge in the background; never raises, never delays the alert."""
        def go():
            try:
                out = self.judge_event(name)
                log.info("AI check %s: %s (%s) %s %s", name, out["verdict"], out["cause"], out["item"], out["reason"])
            except Exception as e:                              # offline, no credit, bad key, ...
                log.warning("AI check %s failed: %s", name, e)
        threading.Thread(target=go, name="ai-check", daemon=True).start()


def audit(folders):
    """Judge every past dumping alert in these folders that has a why picture and no verdict yet,
    then print the comparison with the dashboard's Real/False labels."""
    import yaml
    base = Path(__file__).resolve().parent
    cfg = yaml.safe_load((base / "config.yaml").read_text())
    ai = AICheck(cfg.get("ai_check", {}), base / cfg.get("recording", {}).get("folder", "events"))
    labels = {}
    for lp in [ai.events_dir / "labels.json"] + [Path(f) / "labels.json" for f in folders]:
        if lp.exists():
            labels.update(json.loads(lp.read_text()))
    rows = []
    for folder in map(Path, folders):
        for why in sorted(folder.glob("*_dumping_why.jpg")):
            name = why.name[:-len("_why.jpg")]
            done = folder / f"{name}_ai.json"
            if done.exists():
                out = json.loads(done.read_text())
            else:
                try:
                    out = ai.judge_event(name, folder)
                except Exception as e:
                    print(f"{name}: failed: {e}")
                    continue
            label = labels.get(f"{name}.jpg", {}).get("label", "-")
            rows.append((name, label, out))
            print(f"{name}  label={label:5}  AI={out['verdict']:11} {out['cause']:24} {out['item'][:20]:20} {out['reason']}",
                  flush=True)
    agree = sum(1 for _, l, o in rows if (l == "false" and o["verdict"] == "not_dumping")
                or (l == "real" and o["verdict"] == "dumping"))
    labelled = sum(1 for _, l, _ in rows if l in ("false", "real"))
    tin = sum(o.get("input_tokens", 0) for _, _, o in rows)
    tout = sum(o.get("output_tokens", 0) for _, _, o in rows)
    print(f"\n{len(rows)} alerts; AI agrees with the label on {agree} of {labelled} labelled. "
          f"Tokens: {tin} in, {tout} out.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    audit(sys.argv[1:] or ["events"])
