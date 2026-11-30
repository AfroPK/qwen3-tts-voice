"""Step 10: call the reader from any pipeline, without its dependencies.

    import sys; sys.path.insert(0, "/path/to/qwen3-tts-voice/inference")
    import qwen_engine
    got = qwen_engine.read([{"id": "ch01", "text": "..."}], work_dir)      # {id: wav Path, or None = use your fallback}
    ok  = qwen_engine.read_file("One line of text.", "out.wav", work_dir)  # one text -> out.wav (+ RVC), True/False

It runs qwen_vo.py in the qwen venv as a subprocess (so your pipeline's own Python needs none of torch/qwen-tts),
streams its progress, enforces an optional time budget, and parses report.json. A take that did not pass every
check comes back as None: keep your old TTS as the fallback for exactly those items.

Config (env, see config.example.env):
  QWEN_PY          python of the qwen venv                       (required)
  QWEN_MODEL       merged weights with the Base config           (required)
  QWEN_REF         pinned reference clip                          (required)
  QWEN_REF_TEXT    its transcript (.txt)                          (required)
  VOICE_ENGINE     "qwenft" (default) or anything else = off -> enabled() is False
  RVC_*            see rvc/rvc_convert.py (only used by read_file / rvc())
"""
import json
import os
import signal
import subprocess
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOISE = ("SoX", "sox", "path var", "flash", "***", "Warning", "warn", "speaker_encoder", "IS expected",
         "IS NOT expected", "pad_token", "Setting `pad")


def enabled():
    return os.environ.get("VOICE_ENGINE", "qwenft").lower() == "qwenft"


def _env(k):
    v = os.environ.get(k)
    if not v:
        raise RuntimeError(f"{k} is not set (see config.example.env)")
    return v


def _whisper_up():
    svc = os.environ.get("WHISPER_SERVICE")
    if svc:   # a killed reader can't restart Whisper itself
        subprocess.run(["sudo", "-n", "systemctl", "start", svc], check=False)


def read(items, work, timeout=None, label="qwen"):
    """items: [{"id": str, "text": str}]. Returns {id: wav Path or None}."""
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    (work / "in.json").write_text(json.dumps(items, indent=1))
    (work / "report.json").unlink(missing_ok=True)
    for it in items:
        (work / f"{it['id']}.wav").unlink(missing_ok=True)
    cmd = [_env("QWEN_PY"), str(HERE / "qwen_vo.py"), str(work / "in.json"), str(work), "--resume",
           "--model", _env("QWEN_MODEL"), "--ref", _env("QWEN_REF"), "--ref-text", _env("QWEN_REF_TEXT")]
    print(f"  [{label}] Qwen voice: {len(items)} item(s), {sum(len(i['text'].split()) for i in items)} words", flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    fired = threading.Event()

    def _kill():
        fired.set()
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    timer = threading.Timer(timeout, _kill) if timeout else None
    if timer:
        timer.daemon = True; timer.start()
    try:
        for line in p.stdout:
            if line.strip() and not any(n in line for n in NOISE):
                print(f"  [{label}] {line.rstrip()}", flush=True)
        p.wait()
    finally:
        if timer:
            timer.cancel()
    if fired.is_set() or p.returncode or not (work / "report.json").exists():
        print(f"  [{label}] Qwen voice {'hit its time budget (chunks kept for --resume)' if fired.is_set() else 'failed'}",
              flush=True)
        _whisper_up()
        return {it["id"]: None for it in items}
    rep = json.loads((work / "report.json").read_text())
    res = {}
    for it in items:
        rows = [r for r in rep if r["id"] == it["id"]]
        wav = work / f"{it['id']}.wav"
        res[it["id"]] = wav if rows and all(r["ok"] for r in rows) and wav.exists() else None
    return res


def rvc(wav):
    """RVC pass in place (rvc/rvc_convert.py)."""
    import sys
    sys.path.insert(0, str(HERE.parent / "rvc"))
    import rvc_convert
    if rvc_convert.enabled():
        rvc_convert.convert(wav)


def read_file(text, out_wav, work, label="qwen", timeout=1800, apply_rvc=True):
    """One text -> out_wav (Qwen + RVC). True on a clean take, False -> use your fallback TTS."""
    import shutil
    got = read([{"id": "vo", "text": text}], work, timeout=timeout, label=label).get("vo")
    if not got:
        return False
    out_wav = Path(out_wav)
    tmp = out_wav.with_name(out_wav.stem + ".qwen.wav")
    shutil.copyfile(got, tmp)
    if apply_rvc:
        rvc(tmp)
    tmp.replace(out_wav)
    return out_wav.stat().st_size > 2000
