"""Isolated R2 workers and pinned D dependencies. No board, decoder or network access."""
import contextlib
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SRC = Path(__file__).resolve().parent
ASR = SRC.parents[1]
CORE = ASR / "correction"
DATA = SRC / "data"
MODES = {"P0": None, "P3": None, "P3_DICT": "DICT", "P3_FULL": "FULL",
         "P3_NOCTX": "NOCTX", "P0_FULL": "FULL"}
BRIDGE_SHA = "ab1ccca13211ad1b50d2bcf264f1c4db835578130853d56776740c75032c26cd"
D_FILES = {"dialogue/" + k + ".py" for k in ("engine","checklist","__init__","faq")}
D_FILES |= {"data/faq/QA.csv", "data/faq/domain_terms.csv"}

def need(condition, message):
    if not condition:
        raise ValueError(message)

def load(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def atom(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

def view(engine, sid):
    live = engine.sessions.get(sid)
    return {"items": None if live is None or live.checklist is None else list(live.checklist),
            "pending": bool(live and live.pending_edit is not None)}

def event(sid, tid, text, status="ok"):
    return dict(event="turn", session_id=sid, turn_id=tid, text=text, status=status,
                deliver_to_d=status=="ok", d_status=status)

def prepare_dialogue(git_dir, dest):
    """Read public blobs by commit, do not check out D, edit its files or write to Git."""
    pins = load(DATA / "dialogue_pins.json")
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0",
               GIT_OPTIONAL_LOCKS="0", GIT_ALLOW_PROTOCOL="")
    for version in ("frozen", "current"):
        pin = pins[version]
        need(set(pin["files"]) == D_FILES, "unexpected D files")
        for rel, desc in pin["files"].items():
            rev = pin["commit"] + ":" + rel
            proc = subprocess.run(["git", "-C", str(git_dir), "cat-file", "blob", rev],
                capture_output=True, env=env, timeout=15)
            need(proc.returncode == 0, "Missing public D object: " + rev + ". See README.md.")
            buf = proc.stdout
            need(hashlib.sha256(buf).hexdigest() == desc["sha256"], rel)
            need(hashlib.sha1(b"blob " + str(len(buf)).encode() + b"\0" + buf).hexdigest() == desc["blob"], rel)
            target = dest / version / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                output.write(buf)

@contextlib.contextmanager
def dialogue(directory, version="frozen"):
    """Both versions remain outside the business checkout and cannot share a module cache."""
    need(version in {"frozen", "current"}, version)
    directory = directory / version
    bridge = ASR / "dialogue_bridge.py"
    need(hashlib.sha256(bridge.read_bytes().replace(b"\r\n",b"\n")).hexdigest() == BRIDGE_SHA,
         "B bridge revision changed")
    shutil.copyfile(bridge, directory / "dialogue_bridge.py")
    def related(name):
        return name in {"dialogue", "dialogue_bridge"} or name.startswith("dialogue.")
    need(not any(related(k) for k in sys.modules), "D must not already be imported")
    sys.path.insert(0, str(directory))
    importlib.invalidate_caches()
    try:
        import dialogue as d
        import dialogue_bridge as b
        need(Path(d.__file__).parent.parent == directory and Path(b.__file__).parent == directory,
             "Unexpected import root")
        yield d, b
    finally:
        sys.path.remove(str(directory))
        for key in list(sys.modules):
            if related(key):
                del sys.modules[key]

@contextlib.contextmanager
def worker(mode):
    """Pass only the frozen text and an optional observed snapshot to a fresh interpreter."""
    need(mode in ("DICT","FULL","NOCTX"),"bad mode")
    with tempfile.TemporaryDirectory(prefix="r2_text_") as name:
        box = Path(name)
        for filename in ["terms.json", "correction.py"] + ([] if mode=="DICT" else ["sounds.tsv"]):
            shutil.copyfile(CORE / filename, box / filename)
        shutil.copyfile(SRC / "worker.py", box / "worker.py")
        env = {k: os.environ[k] for k in ("SystemRoot","WINDIR","TMP","TEMP","TMPDIR","LANG","LC_ALL")
               if k in os.environ}
        cmd = [sys.executable, "-I", "-S", "-B", "-X", "utf8", "worker.py", name, mode]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=box, env=env)
        def ask(raw, state=None):
            msg = dict(raw=raw)
            if mode == "FULL":
                msg["snapshot"] = state
            proc.stdin.write((atom(msg)+"\n").encode("utf8"))
            proc.stdin.flush()
            result, ns = json.loads(proc.stdout.readline())
            need(result["raw_text"]==raw and result["mode"]==mode, "IPC response mismatch")
            return result, ns
        try:
            yield ask
        finally:
            proc.stdin.close()
            try:
                rc=proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            finally:
                proc.stdout.close()
            need(rc==0, "worker failed")
