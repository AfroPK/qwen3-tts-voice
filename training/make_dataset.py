"""Step 3: build the fine-tune dataset from your own recordings.

Transcribes each recording with faster-whisper (word timestamps), cuts it into sentence-sized clips of 2-14 s at
natural pauses, keeps only clips with a normal speaking rate (7-22 characters/s) and enough level, converts them to
24 kHz mono and normalises them to about -20 dBFS. Writes <out>/wavs/*.wav, <out>/train.jsonl and <out>/ref.wav.

    python make_dataset.py --src recordings/ --ref my_ref.wav --out data/

--src     folder of .wav/.mp3/.m4a/.flac files of ONLY your voice (no music, no other speakers). 15-30 min is enough.
--ref     one clean 8-12 s clip of your voice. Qwen's speaker encoder turns it into the speaker embedding.
--prompt  a sentence in your own style; it nudges Whisper towards punctuation (needed to cut at sentence ends).
--compute int8 works on every NVIDIA card (Pascal/GTX 10xx can't do int8_float16); float16 is faster on newer cards.
Needs: pip install faster-whisper soundfile numpy, and ffmpeg on PATH.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--out", default="data")
ap.add_argument("--prompt", default="Okay, so here's the thing: I ranked the best moments, and honestly? "
                                    "Number one surprised me. Let's get into it.")
ap.add_argument("--model", default="mobiuslabsgmbh/faster-whisper-large-v3-turbo")
ap.add_argument("--device", default="cuda")
ap.add_argument("--compute", default="int8")
ap.add_argument("--language", default="en")
ap.add_argument("--min-secs", type=float, default=2.0)
ap.add_argument("--max-secs", type=float, default=13.5)
a = ap.parse_args()

SRC, OUT, SR = Path(a.src), Path(a.out), 24000
(OUT / "wavs").mkdir(parents=True, exist_ok=True)

from faster_whisper import WhisperModel  # noqa: E402

wm = WhisperModel(a.model, device=a.device, compute_type=a.compute)


def words_of(path):
    segs, _ = wm.transcribe(str(path), language=a.language, initial_prompt=a.prompt, word_timestamps=True,
                            vad_filter=True, condition_on_previous_text=True)
    return [{"word": w.word, "start": w.start, "end": w.end} for s in segs for w in s.words if w.word.strip()]


def load24(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


rows, stats = [], {"kept": 0, "too_short": 0, "odd_rate": 0, "too_quiet": 0}
files = sorted(p for p in SRC.iterdir() if p.suffix.lower() in (".wav", ".mp3", ".m4a", ".flac", ".ogg"))
if not files:
    raise SystemExit(f"no audio files in {SRC}")
for f in files:
    words, audio = words_of(f), load24(f)
    print(f.name, len(words), "words", flush=True)
    segs, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        dur = cur[-1]["end"] - cur[0]["start"]
        gap = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else 9
        end_sent = w["word"].strip()[-1:] in ".?!"
        # cut at a sentence end with a pause, at any long pause, or when the clip is getting long
        if (end_sent and dur >= a.min_secs and gap > 0.15) or gap > 1.0 or (dur >= 9 and gap > 0.35) or dur >= a.max_secs:
            segs.append(cur); cur = []
    if cur:
        segs.append(cur)
    for k, s in enumerate(segs):
        st, en = max(0, s[0]["start"] - 0.12), s[-1]["end"] + 0.18      # small pads so no word edge is clipped
        text = "".join(w["word"] for w in s).strip()
        dur = en - st
        if dur < a.min_secs - 0.2 or len(text.split()) < 3:
            stats["too_short"] += 1; continue
        if not 7 <= len(text) / dur <= 22:                               # bad timestamps or mumbled
            stats["odd_rate"] += 1; continue
        clip = audio[int(st * SR):int(en * SR)].copy()
        rms = float(np.sqrt(np.mean(clip ** 2)) + 1e-9)
        if 20 * np.log10(rms) < -45:
            stats["too_quiet"] += 1; continue
        clip *= min(10 ** (-20 / 20) / rms, 0.95 / (np.abs(clip).max() + 1e-9))
        name = f"{f.stem}_{k:04d}.wav"
        sf.write(OUT / "wavs" / name, clip, SR, subtype="PCM_16")
        rows.append({"audio": f"wavs/{name}", "text": text, "ref_audio": "ref.wav", "language": "English",
                     "secs": round(dur, 2)})
        stats["kept"] += 1

sf.write(OUT / "ref.wav", load24(a.ref), SR, subtype="PCM_16")
with open(OUT / "train.jsonl", "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(stats, "| minutes kept:", round(sum(r["secs"] for r in rows) / 60, 1))
for r in rows[:6]:
    print(f"  {r['secs']:5.1f}s  {r['text']}")
