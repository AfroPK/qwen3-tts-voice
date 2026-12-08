"""Step 10: call the reader from any pipeline, without its dependencies.

    import sys; sys.path.insert(0, "/path/to/qwen3-tts-voice/inference")
    import qwen_engine
    got = qwen_engine.read([{"id": "ch01", "text": "..."}], work_dir)      # {id: wav Path, or None = use your fallback}
    ok  = qwen_engine.read_file("One line of text.", "out.wav", work_dir)  # one text -> out.wav (+ optional RVC)

It runs qwen_vo.py in the qwen venv as a subprocess (so your pipeline's own Python needs none of torch/qwen-tts),
streams its progress, enforces an optional time budget, and parses report.json. Pass `pin="ranking"` (or another
named pin in QWEN_REF_DIR / beside QWEN_REF) to switch delivery style without changing the model, and pass
`accept_flawed=True` to keep Qwen's best take instead of falling back to another TTS.

Config (env, see config.example.env):
  QWEN_PY          python of the qwen venv                       (required)
  QWEN_MODEL       merged weights with the Base config           (required)
  QWEN_REF         default pinned reference clip                 (required)
  QWEN_REF_TEXT    its transcript (.txt)                         (required)
  QWEN_REF_DIR     optional folder for named pins (<pin>_pin.wav/.txt; defaults to QWEN_REF's parent dir)
  VOICE_ENGINE     "qwenft" (default) or anything else = off -> enabled() is False
  RVC_*            see rvc/rvc_convert.py (only used by read_file / rvc(); set RVC=0 for raw mastered Qwen)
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


def _resolve_pin(pin):
    if not pin:
        return _env("QWEN_REF"), _env("QWEN_REF_TEXT")
    ref_dir = Path(os.environ.get("QWEN_REF_DIR") or Path(_env("QWEN_REF")).parent)
    return str(ref_dir / f"{pin}_pin.wav"), str(ref_dir / f"{pin}_pin.txt")


def read(items, work, timeout=None, label="qwen", pin=None, accept_flawed=False):
    """items: [{"id": str, "text": str, "must"?: dict}]. Returns {id: wav Path or None}.
    accept_flawed=True returns Qwen's best take even if a chunk stayed flagged after all rounds."""
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    (work / "in.json").write_text(json.dumps(items, indent=1))
    (work / "report.json").unlink(missing_ok=True)
    for it in items:
        (work / f"{it['id']}.wav").unlink(missing_ok=True)
    ref_wav, ref_txt = _resolve_pin(pin)
    cmd = [_env("QWEN_PY"), str(HERE / "qwen_vo.py"), str(work / "in.json"), str(work), "--resume",
           "--model", _env("QWEN_MODEL"), "--ref", ref_wav, "--ref-text", ref_txt]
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
        clean = rows and all(r["ok"] for r in rows)
        res[it["id"]] = wav if wav.exists() and (clean or accept_flawed) else None
        if wav.exists() and not clean and accept_flawed:
            print(f"  [{label}] {it['id']}: keeping best Qwen take ({sum(not r['ok'] for r in rows)} flagged chunk(s))",
                  flush=True)
    return res


def rvc(wav):
    """RVC pass in place (rvc/rvc_convert.py)."""
    import sys
    sys.path.insert(0, str(HERE.parent / "rvc"))
    import rvc_convert
    if rvc_convert.enabled():
        rvc_convert.convert(wav)


def read_file(text, out_wav, work, label="qwen", timeout=1800, apply_rvc=True, pin=None, accept_flawed=False):
    """One text -> out_wav (Qwen + optional RVC). True on a clean take, False -> use your fallback TTS."""
    import shutil
    got = read([{"id": "vo", "text": text}], work, timeout=timeout, label=label, pin=pin,
               accept_flawed=accept_flawed).get("vo")
    if not got:
        return False
    out_wav = Path(out_wav)
    tmp = out_wav.with_name(out_wav.stem + ".qwen.wav")
    shutil.copyfile(got, tmp)
    if apply_rvc:
        rvc(tmp)
    tmp.replace(out_wav)
    return out_wav.stat().st_size > 2000
