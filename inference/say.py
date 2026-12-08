"""Quick test: text -> broadcast-mastered wav in your voice (fine-tuned Qwen3-TTS, pinned, checked).

    python say.py "Number one. He actually jumped and lost his entire drink." out.wav [--pin ranking]

Uses the same config as qwen_engine.py (config.example.env). Exit code 0 = clean take, 1 = it never passed the checks.
"""
import argparse
import sys
import tempfile

import qwen_engine

ap = argparse.ArgumentParser()
ap.add_argument("text")
ap.add_argument("out")
ap.add_argument("--pin", help="named pin (<pin>_pin.wav/.txt in QWEN_REF_DIR or beside QWEN_REF)")
ap.add_argument("--accept-flawed", action="store_true", help="keep best Qwen take even if a chunk stayed flagged")
a = ap.parse_args()
with tempfile.TemporaryDirectory() as work:
    ok = qwen_engine.read_file(a.text, a.out, work, label="say", pin=a.pin, accept_flawed=a.accept_flawed)
print("wrote" if ok else "FAILED:", a.out)
sys.exit(0 if ok else 1)
