"""Step 9: the RVC pass. Converts a finished TTS wav into your trained RVC voice, in place, through Applio.

    python rvc_convert.py take.wav [more.wav ...]

TTS sets the words, pacing and accent; RVC replaces the timbre with the model trained on your recordings. In every
blind test the RVC version won, and with RVC on top the engines sounded much closer to each other: RVC mattered
more than the TTS engine.

Env:
  APPLIO          Applio checkout (has core.py and .venv)                   (required)
  RVC_PTH         voice model .pth (the small exported one, not G_*.pth)     (required)
  RVC_INDEX       its .index file                                           (required)
  RVC_INDEX_RATE  default 0.5 (0.75 slurred words)    RVC_PROTECT  default 0.33
  RVC=0           turn the pass off
GPU when there is >= 1.8 GB free, else CPU (slower, same result: ~30 s per line on CPU, ~10 s per chapter on GPU).
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def enabled():
    return os.environ.get("RVC", "1") != "0"


def _free_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return int(out.split()[0])
    except Exception:
        return 0


def convert(wav):
    """Replace `wav` with the RVC version. Raises if both GPU and CPU attempts fail (never mixes voices)."""
    applio = Path(os.environ["APPLIO"]).expanduser()
    pth, idx = os.path.expanduser(os.environ["RVC_PTH"]), os.path.expanduser(os.environ["RVC_INDEX"])
    wav = Path(wav)
    tmp = Path(tempfile.mkdtemp(prefix="rvc_"))
    out = tmp / "out.wav"
    err = ""
    try:
        for use_gpu in ([True, False] if _free_mb() > 1800 else [False]):
            env = dict(os.environ)
            if not use_gpu:
                env["CUDA_VISIBLE_DEVICES"] = ""
            r = subprocess.run([str(applio / ".venv/bin/python"), "core.py", "infer", "--input-path", str(wav),
                                "--output-path", str(out), "--pth-path", pth, "--index-path", idx,
                                "--index-rate", os.environ.get("RVC_INDEX_RATE", "0.5"),
                                "--protect", os.environ.get("RVC_PROTECT", "0.33"), "--f0-method", "rmvpe",
                                "--pitch", "0", "--volume-envelope", "1", "--export-format", "WAV"],
                               cwd=applio, env=env, capture_output=True, text=True, timeout=3600)
            if out.exists() and out.stat().st_size > 2000:
                shutil.move(str(out), str(wav))
                print(f"  [rvc] {wav.name} ({'gpu' if use_gpu else 'cpu'})", flush=True)
                return wav
            err = (r.stderr or r.stdout).strip()[-600:]
        raise RuntimeError(f"RVC failed on {wav.name}: {err}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for f in sys.argv[1:]:
        convert(f)
