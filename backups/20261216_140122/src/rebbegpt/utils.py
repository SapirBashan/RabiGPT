import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("RebbeGPT")

def setup_log(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    log.handlers.clear()
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    log.propagate = False

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(value):
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()

def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    temp.replace(path)

def save(path, obj):
    atomic_write(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def save_rows(path, rows):
    atomic_write(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in rows))

def read_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
