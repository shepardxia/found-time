"""Publish this minute and the next while the widget is ticking.

Keep the model loaded for fresh passages. Below 50% on battery, draw from
the last eight passages for that minute and generate only on a miss.
"""
import asyncio, datetime, json, random, subprocess, time
from collections import defaultdict, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT, STORE, HEARTBEAT = HERE / "clock.json", HERE / "store.jsonl", HERE / ".tick"
KEEP = 8
LOW_BATTERY = 50
IDLE_EXIT = 300             # seconds without a tick before exiting

def on_low_battery():
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    pct = next((int(t.rstrip("%;")) for t in out.split() if t.endswith("%;")), 100)
    return "discharging" in out and pct < LOW_BATTERY

def load_store():
    store = defaultdict(lambda: deque(maxlen=KEEP))
    if STORE.exists():
        with STORE.open(encoding="utf-8") as f:
            for raw in f:
                line = json.loads(raw)
                store[line["time"]].append(line)
    return store

def publish(lines):
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"lines": lines}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT)

async def main():
    clock = store = None
    lines = {}
    while time.time() - HEARTBEAT.stat().st_mtime <= IDLE_EXIT:
        if not on_low_battery():
            store = None
        elif store is None:
            clock = None
            store = load_store()

        now = datetime.datetime.now()
        wanted = {t.strftime("%H:%M"): t for t in (now, now + datetime.timedelta(minutes=1))}
        lines = {k: v for k, v in lines.items() if k in wanted}
        for key, when in wanted.items():
            if key in lines:
                continue
            if store is not None and store[key]:
                line = random.choice(store[key])
            else:
                if clock is None:
                    from gen import Clock
                    clock = Clock()
                line = await clock.generate(when)
                if not line:
                    continue
                with STORE.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
                if store is not None:
                    store[key].append(line)
            lines[key] = line
            publish(lines)

        # Wake just after the widget switches to the next minute.
        await asyncio.sleep(61 - time.time() % 60)

if __name__ == "__main__":
    asyncio.run(main())
