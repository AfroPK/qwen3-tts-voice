"""Step 4: turn every clip into Qwen3-TTS speech codes (12.5 frames/s x 16 codebooks).

    python prep_codes.py --base models/Qwen3-TTS-12Hz-1.7B-Base --data data/

Reads <data>/train.jsonl, writes <data>/train_with_codes.jsonl. Needs the qwen venv (see requirements.txt) and a GPU
(about 1 GB). Takes a minute for ~150 clips.
"""
import argparse
import json
from pathlib import Path

from qwen_tts import Qwen3TTSTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="folder of Qwen/Qwen3-TTS-12Hz-1.7B-Base (has speech_tokenizer/)")
ap.add_argument("--data", default="data")
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()

D = Path(a.data)
rows = [json.loads(line) for line in open(D / "train.jsonl", encoding="utf-8")]
tok = Qwen3TTSTokenizer.from_pretrained(str(Path(a.base) / "speech_tokenizer"), device_map=a.device)
out = []
for i in range(0, len(rows), 8):
    batch = rows[i:i + 8]
    enc = tok.encode([str(D / r["audio"]) for r in batch])
    for codes, r in zip(enc.audio_codes, batch):
        r["audio_codes"] = codes.cpu().tolist()
        out.append(r)
with open(D / "train_with_codes.jsonl", "w", encoding="utf-8") as fh:
    for r in out:
        fh.write(json.dumps(r) + "\n")
c = out[0]["audio_codes"]
print(len(out), "rows; first clip:", len(c), "frames x", len(c[0]), "codebooks for", out[0]["secs"], "s")
