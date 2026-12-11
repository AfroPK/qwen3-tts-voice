"""Step 7: generate candidate studio anchor clips for Acoustic-Anchored v4 Continuation.

    python inference/pin_candidates.py \
      --model models/myvoice-cv-v1 --speaker myvoice --style documentary --out anchors/

Reads each ~10-15 s line in pure CustomVoice mode (no anchor) so every take explores a slightly different
mic distance, warmth, and cadence. Listen, pick the single warmest, cleanest studio take that sounds most
like you, and copy it to:
    ref/studio_anchor.wav   and   ref/studio_anchor.txt

In v4 inference (`qwen_vo.py`), untagged narration chunks condition on this ONE golden studio anchor (`ref_code`
+ speaker row 3000 + `instruct_ids`), locking your mic distance and tone from 0:00 to 15:00 — while explicit
emote tags (`[laugh]`, `[whisper]`, `[sigh]`, `[gasp]`, `[scoff]`) automatically drop the anchor so emotes
stay 100% expressive and unconstrained.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_vo import resolve_style_instruct, trim  # noqa: E402

DEFAULT = [
    (
        "Long ago, in a village beside the wide river, people gathered around the evening fire to listen "
        "to a story that had traveled through ten generations, carrying every secret of the valley inside its rhythm."
    ),
    (
        "Before a single word was spoken in the courtyard, the drummer raised both hands, struck the warm "
        "goatskin, and sent a low, steady pulse rolling across the hills until every neighbor knew the council had begun."
    ),
    (
        "At first glance the artifact looked completely ordinary, just carved wood and braided cord resting "
        "under museum glass, yet its quiet history connected empires, ocean crossings, and entire cities in a single line."
    ),
    (
        "Every great discovery starts with someone refusing to ignore a tiny detail everyone else walked right "
        "past, asking one simple question out loud until the whole picture suddenly snaps into sharp focus."
    ),
    (
        "Okay, so here is the wild part about what happened next. I watched this three times back to back, "
        "and honestly, the twist at the very end completely caught me off guard."
    ),
]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="merged CustomVoice model directory (merge_lora.py output)")
ap.add_argument("--speaker", default="myvoice")
ap.add_argument("--style", default="documentary", help="story | documentary | science | ranking | hype")
ap.add_argument("--instruct", default=None, help="optional explicit CustomVoice direction")
ap.add_argument("--out", default="anchors")
ap.add_argument("--texts", help="text file, one line per candidate (aim for 30-40 words = ~10-15 s)")
ap.add_argument("--language", default="English")
ap.add_argument("--seed", type=int, default=100)
a = ap.parse_args()

texts = [t.strip() for t in open(a.texts, encoding="utf-8")] if a.texts else DEFAULT
texts = [t for t in texts if t]
instruct = resolve_style_instruct(a.style, a.instruct)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

from qwen_tts import Qwen3TTSModel  # noqa: E402

m = Qwen3TTSModel.from_pretrained(a.model, device_map="cuda:0", dtype=torch.float16, attn_implementation="sdpa")
meta = []
for i, t in enumerate(texts, 1):
    torch.manual_seed(a.seed + i)
    w, sr = m.generate_custom_voice(
        text=t,
        speaker=a.speaker,
        language=a.language,
        instruct=instruct,
        non_streaming_mode=True,
        max_new_tokens=600,
        temperature=0.80,
        top_p=0.92,
        subtalker_temperature=0.75,
        repetition_penalty=1.04,
    )
    w = trim(np.asarray(w[0], dtype=np.float32), sr)
    sf.write(out / f"anchor_{i}.wav", w, sr, subtype="PCM_16")
    (out / f"anchor_{i}.txt").write_text(t, encoding="utf-8")
    meta.append({"n": i, "secs": round(len(w) / sr, 1), "text": t, "instruct": instruct})
    print(f"anchor_{i}: {len(w) / sr:.1f}s  {t}", flush=True)

json.dump(meta, open(out / "candidates.json", "w", encoding="utf-8"), indent=1)
print("Listen to", out, "— then copy the best take to ref/studio_anchor.wav + ref/studio_anchor.txt")
