"""Step 8: make candidate clips for the pinned reference.

    python pin_candidates.py --model models/myvoice-ep12 --speaker myvoice --out pins/ [--texts my_lines.txt] [--rvc]

Reads each line of --texts (default: 5 built-in lines of ~10 s) in the fine-tuned voice WITHOUT a pin
(custom_voice mode, merged folder with the custom_voice config), so every candidate is a different "take" of the
voice: different energy, room and pace. Listen, pick the one that sounds most like you, then copy
pins/pin_N.wav and pins/pin_N.txt to ref/pin.wav and ref/pin.txt. Every later chunk is read to match it, so pick
the energy you want for the whole channel (a storytelling pin and a hype pin give very different reads).
--rvc also writes pins/pin_N_rvc.wav (needs the RVC env, see config.example.env) - judge both, pin the raw one.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_vo import trim  # noqa: E402

DEFAULT = [
    "Long ago, in a village by the river, there lived a clever tortoise who always found a way out of trouble, no matter how deep.",
    "Okay, so here's the thing. I ranked the best moments from this week, and honestly, number one completely caught me off guard.",
    "The market was loud that morning. Traders called out their prices, children ran between the stalls, and the smell of fresh bread filled the air.",
    "Every story has a lesson hidden inside it. Sometimes you see it straight away, and sometimes it takes years before it finally makes sense.",
    "Right, let's get into it. Five clips, one winner, and I promise you are not ready for what happens at number one.",
]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="merged folder with the custom_voice config (merge_lora.py output)")
ap.add_argument("--speaker", default="myvoice")
ap.add_argument("--out", default="pins")
ap.add_argument("--texts", help="text file, one line per candidate (aim for 25-30 words = ~10 s)")
ap.add_argument("--language", default="English")
ap.add_argument("--seed", type=int, default=100)
ap.add_argument("--rvc", action="store_true")
a = ap.parse_args()

texts = [t.strip() for t in open(a.texts, encoding="utf-8")] if a.texts else DEFAULT
texts = [t for t in texts if t]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
from qwen_tts import Qwen3TTSModel  # noqa: E402

m = Qwen3TTSModel.from_pretrained(a.model, device_map="cuda:0", dtype=torch.float16, attn_implementation="sdpa")
meta = []
for i, t in enumerate(texts, 1):
    torch.manual_seed(a.seed + i)
    w, sr = m.generate_custom_voice(text=t, speaker=a.speaker, language=a.language, max_new_tokens=500)
    w = trim(np.asarray(w[0], dtype=np.float32), sr)
    sf.write(out / f"pin_{i}.wav", w, sr)
    (out / f"pin_{i}.txt").write_text(t, encoding="utf-8")
    meta.append({"n": i, "secs": round(len(w) / sr, 1), "text": t})
    print(f"pin_{i}: {len(w) / sr:.1f}s  {t}")
json.dump(meta, open(out / "candidates.json", "w"), indent=1)
if a.rvc:
    del m; torch.cuda.empty_cache()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rvc"))
    import shutil
    import rvc_convert
    for i in range(1, len(texts) + 1):
        dst = out / f"pin_{i}_rvc.wav"
        shutil.copyfile(out / f"pin_{i}.wav", dst)
        rvc_convert.convert(dst)
print("listen to", out, "- then copy the winner to ref/pin.wav + ref/pin.txt")
