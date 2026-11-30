"""Quick test: text -> wav in your voice (fine-tuned Qwen, pinned, checked) + RVC.

    python say.py "Number one. He actually jumped and lost his entire drink." out.wav [--no-rvc]

Uses the same config as qwen_engine.py (config.example.env). Exit code 0 = clean take, 1 = it never passed the checks.
"""
import argparse
import sys
import tempfile

import qwen_engine

ap = argparse.ArgumentParser()
ap.add_argument("text"); ap.add_argument("out")
ap.add_argument("--no-rvc", action="store_true")
a = ap.parse_args()
with tempfile.TemporaryDirectory() as work:
    ok = qwen_engine.read_file(a.text, a.out, work, label="say", apply_rvc=not a.no_rvc)
print("wrote" if ok else "FAILED:", a.out)
sys.exit(0 if ok else 1)
