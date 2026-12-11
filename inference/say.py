"""Quick test: text -> studio-mastered wav in your fine-tuned voice (CustomVoice + Acoustic-Anchored v4 + emotes).

    python inference/say.py "[laugh] Wait, hold on! You're telling me he parked on the roof?!" out.wav --style hype
    python inference/say.py "[whisper] Nobody dared speak its true name after sundown." out.wav --style story

Uses the same config as qwen_engine.py (config.example.env). Exit code 0 = clean take, 1 = failed checks.
"""
import argparse
import sys
import tempfile

import qwen_engine

ap = argparse.ArgumentParser()
ap.add_argument("text")
ap.add_argument("out")
ap.add_argument("--style", default=None, help="story | documentary | science | ranking | hype")
ap.add_argument("--instruct", default=None, help="explicit CustomVoice emotional direction")
ap.add_argument("--pin", help="legacy named pin (for QWEN_MODE=icl)")
ap.add_argument("--accept-flawed", action="store_true", help="keep best take even if a chunk stayed flagged")
a = ap.parse_args()
with tempfile.TemporaryDirectory() as work:
    ok = qwen_engine.read_file(a.text, a.out, work, label="say", pin=a.pin,
                               style=a.style, instruct=a.instruct, accept_flawed=a.accept_flawed)
print("wrote" if ok else "FAILED:", a.out)
sys.exit(0 if ok else 1)
