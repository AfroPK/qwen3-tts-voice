"""Step 9: call the v4 Acoustic-Anchored CustomVoice reader from any pipeline, without its dependencies.

    import sys; sys.path.insert(0, "/path/to/qwen3-tts-voice/inference")
    import qwen_engine
    got = qwen_engine.read([{"id": "ch01", "text": "..."}], work_dir, style="documentary")
    ok  = qwen_engine.read_file("[laugh] Wait, hold on! Did he really do that?", "out.wav", work_dir, style="hype")

Config (env, see config.example.env):
  QWEN_PY           python of the qwen venv                     (required)
  QWEN_MODEL        merged CustomVoice model dir                (required)
  QWEN_SPEAKER      custom speaker name (default: myvoice)
  QWEN_ANCHOR_WAV   studio narrative anchor wav (recommended)
  QWEN_ANCHOR_TXT   its exact transcript (.txt)
  VOICE_ENGINE      "qwenft" (default) or anything else -> enabled() is False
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


def _env(k, required=True):
    v = os.environ.get(k)
    if required and not v:
        raise RuntimeError(f"{k} is not set (see config.example.env)")
    return v


def read(items, work, timeout=None, label="qwen", pin=None, style=None, instruct=None, accept_flawed=False):
    """items: [{"id": str, "text": str, "style"?: str, "instruct"?: str, "must"?: dict}].
    Returns {id: wav Path or None}."""
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    (work / "in.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    (work / "report.json").unlink(missing_ok=True)
    for it in items:
        (work / f"{it['id']}.wav").unlink(missing_ok=True)

    cmd = [_env("QWEN_PY"), str(HERE / "qwen_vo.py"), str(work / "in.json"), str(work), "--resume",
           "--model", _env("QWEN_MODEL")]
    eff_style = style or (pin if pin in ("story", "documentary", "africa", "science", "deepfield", "ranking", "hype") else None)
    if eff_style:
        cmd += ["--style", eff_style]
    if instruct:
        cmd += ["--instruct", instruct]
    if os.environ.get("QWEN_ANCHOR_WAV"):
        cmd += ["--anchor-wav", os.environ["QWEN_ANCHOR_WAV"]]
    if os.environ.get("QWEN_ANCHOR_TXT"):
        cmd += ["--anchor-txt", os.environ["QWEN_ANCHOR_TXT"]]
    if pin and os.environ.get("QWEN_REF"):
        ref_dir = Path(os.environ.get("QWEN_REF_DIR") or Path(os.environ["QWEN_REF"]).parent)
        if (ref_dir / f"{pin}_pin.wav").exists():
            cmd += ["--ref", str(ref_dir / f"{pin}_pin.wav"), "--ref-text", str(ref_dir / f"{pin}_pin.txt")]

    print(f"  [{label}] Qwen voice ({eff_style or 'default'}): {len(items)} item(s), {sum(len(i['text'].split()) for i in items)} words",
          flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    fired = threading.Event()

    def _kill():
        fired.set()
        try: os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError: pass

    timer = threading.Timer(timeout, _kill) if timeout else None
    if timer: timer.daemon = True; timer.start()
    try:
        for line in p.stdout:
            if line.strip() and not any(n in line for n in NOISE):
                print(f"  [{label}] {line.rstrip()}", flush=True)
        p.wait()
    finally:
        if timer: timer.cancel()
        if fired.is_set() and os.environ.get("WHISPER_SOCKET"):
            subprocess.run(["sudo", "-n", "systemctl", "start", os.environ["WHISPER_SOCKET"]], check=False)

    if fired.is_set():
        print(f"  [{label}] Qwen voice hit its time budget; finished chunks are kept for resume", flush=True)
        return {it["id"]: None for it in items}
    if p.returncode or not (work / "report.json").exists():
        print(f"  [{label}] Qwen voice failed (exit {p.returncode})", flush=True)
        return {it["id"]: None for it in items}

    rep = json.loads((work / "report.json").read_text(encoding="utf-8"))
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


def read_file(text, out_wav, work, label="qwen", timeout=1800, pin=None, style=None, instruct=None, accept_flawed=False):
    import shutil
    got = read([{"id": "vo", "text": text}], work, timeout=timeout, label=label, pin=pin,
               style=style, instruct=instruct, accept_flawed=accept_flawed).get("vo")
    if not got:
        return False
    out_wav = Path(out_wav); tmp = out_wav.with_name(out_wav.stem + ".qwen.wav")
    shutil.copyfile(got, tmp)
    tmp.replace(out_wav)
    return out_wav.stat().st_size > 2000
