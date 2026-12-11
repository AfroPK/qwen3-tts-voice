<p align="center">
  <img src=".github/assets/header.png" alt="QWEN3-TTS VOICE: fine-tune · anchor · master" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/%7B%20local%20ai%20%7D-D6246E?style=for-the-badge&labelColor=0B0608" alt="{ local ai }">
  <img src="https://img.shields.io/badge/Qwen3--TTS%201.7B%20CustomVoice-0B0608?style=for-the-badge&labelColor=0B0608" alt="Qwen3-TTS 1.7B CustomVoice">
  <img src="https://img.shields.io/badge/Acoustic--Anchored%20v4-0B0608?style=for-the-badge&labelColor=0B0608" alt="Acoustic-Anchored v4">
  <img src="https://img.shields.io/badge/Native%20Emotes-0B0608?style=for-the-badge&labelColor=0B0608" alt="Native Emotes">
  <img src="https://img.shields.io/badge/status-in%20production-D6246E?style=for-the-badge&labelColor=0B0608" alt="status: in production">
</p>

<p><img src=".github/assets/section-about.png" alt="01 About" width="100%"></p>

**`{ qwen3-tts-voice }`**: everything it took to make **Qwen3-TTS-12Hz-1.7B-CustomVoice** sound genuinely human in my own voice — with **real laughs, chuckles, whispers, sighs, gasps, scoffs**, zero cross-chunk recording seams, and transparent studio mastering — written as a reproducible guide anyone (or any AI agent) can follow.

I narrate seven automated YouTube / TikTok channels (long-form documentaries, folklore stories, science explainers, and daily reaction Shorts) on a home server with a **6 GB GTX 1060** — using pure fine-tuned `Qwen3-TTS-12Hz-1.7B-CustomVoice` (no RVC, no `afftdn`, no Kaggle required — the entire LoRA trains locally on 6 GB VRAM in ~24 minutes).

> [!IMPORTANT]
> Clone **your own** voice, or a voice whose owner said yes. This repo holds code and docs only: no recordings, no weights, no keys.

<p><img src=".github/assets/section-features.png" alt="02 Features" width="100%"></p>

| | Feature | What it does |
|---|---|---|
| 🎙️ | **100% Dry Studio Dataset + Emotion Anchors** | Uses isolated dry mic clips (zero YouTube music bleed) mixed with ~24% native `CustomVoice` emotional anchors so fine-tuning teaches your voice without erasing native emotions or English homographs (`"live"` `/laɪv/` vs `/lɪv/`). |
| 🧪 | **6 GB Local `CustomVoice` LoRA Trainer** | Trains fp32 LoRA (`r=16`, `lr=2.5e-5`, 8 epochs) + trainable speaker embedding row `3000` directly on `CustomVoice` (`non_streaming_mode=True` with `instruct_ids`) using 24-frame chunked sub-talker + gradient checkpointing (~5.7 GB peak VRAM). |
| 🔗 | **Native-Preserving Merge** | Folds 231 LoRA pairs + speaker row `3000` into `Qwen3-TTS-12Hz-1.7B-CustomVoice` while keeping all native speakers intact. |
| 🎯 | **Acoustic-Anchored `v4` Continuation** | Conditions untagged 52-word narration chunks on ONE golden 10–15 s studio anchor (`ref_code` + speaker row `3000` + `instruct_ids`, decoded together by `speech_tokenizer`), locking mic distance, warmth, and cadence from `0:00` to `15:00` with zero "two different recordings" seams. |
| 🎭 | **Unconstrained Native Emotes** | Inline tags (`[laugh]`, `[chuckle]`, `[sigh]`, `[whisper]`, `[gasp]`, `[scoff]`, `[excited]`, `[solemn]`, `[warm]`) automatically drop the anchor for that chunk and fire empirically verified cues (e.g. `[sigh]` → `"Hhh..."`, never literal `"Sigh..."`). |
| 🛡️ | **Spawned VRAM Isolation + Whisper QC** | Each round runs in a spawned child process (100% CUDA memory reclaimed before Whisper checks), pauses `whisper-server.socket` during Qwen rounds, normalizes Unicode accents (`djé`/`Fodéba`) & decades (`1950s` → `nineteen fifties`), and tolerates emote vocalizations. |
| 🎚️ | **Transparent SM7B Mastering (No `afftdn`)** | Removes destructive spectral denoising so whispers, breaths, and laugh tails stay rich: gentle 70 Hz HPF + SM7B EQ + soft `1.6:1` glue compression + linear `-16 LUFS` gain and `-1.5 dBFS` true-peak limiter. |

<p><img src=".github/assets/section-setup.png" alt="03 Setup" width="100%"></p>

**Needs:** Linux · NVIDIA GPU with 6 GB+ · Python 3.12 · ffmpeg · 15–20 min of **100% dry** studio voice recordings (isolated mic track, zero background music)

```bash
git clone https://github.com/AfroPK/qwen3-tts-voice && cd qwen3-tts-voice
python3.12 -m venv ~/qwen-venv && . ~/qwen-venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
cp config.example.env config.env
```

Then follow [**docs/TUTORIAL.md**](docs/TUTORIAL.md):

1. Gather 15–20 minutes of dry, zero-bleed studio voice clips (e.g. isolated OBS mic track).
2. Slice & transcribe clips (`training/make_dataset.py`), then generate native emotion anchors + studio ECAPA centroid + 12 Hz codes (`training/make_anchors.py`).
3. Train the Emotion-Preserving `CustomVoice` LoRA locally on 6 GB+ GPU (`training/train_lora.py`, ~24 min).
4. Merge into `Qwen3-TTS-12Hz-1.7B-CustomVoice` (`training/merge_lora.py`).
5. Pick one golden 10–15 s studio anchor clip (`QWEN_ANCHOR_WAV` / `QWEN_ANCHOR_TXT`).
6. Read text with `inference/say.py` or `inference/qwen_vo.py`, then plug `inference/qwen_engine.py` into your pipelines.

AI agents: read [AGENTS.md](AGENTS.md) first.

<p><img src=".github/assets/section-how-it-works.png" alt="04 How it works" width="100%"></p>

```
dry studio mic clips ──► make_dataset ──► make_anchors (ECAPA norm15 + ~24% native emotion anchors + 12Hz codes)
                                                │
                                                ▼
                      train_lora (CustomVoice, r=16, lr=2.5e-5, 8 ep, fits 6 GB) ──► merge_lora ──► model + "myvoice"
                                                                                                         │
text (+ optional [laugh]/[whisper]/[sigh]/[gasp]/[scoff]) ──► chunks (≤52 words, 40/90 ms breath trim)  │
        │                                                                                                ▼
        ├── untagged chunk ──► Acoustic-Anchored Continuation (ref_code + spk_3000 + instruct_ids @ 0.80/0.92/0.75)
        └── emote tag      ──► Unconstrained CustomVoice (verified cue + emote instruct @ 0.84/0.94/0.78)
                                                │
                                                ▼
        spawned worker exits (100% VRAM free) ──► Whisper QC (accents, decades, emote-filler safe) ──► re-read bad chunks
                                                │
                                                ▼
        per-chunk RMS level (-20 dB; whispers -23.5 dB) ──► transparent SM7B EQ + glue comp + linear -16 LUFS ──► out.wav
```

<p><img src=".github/assets/section-docs.png" alt="05 Docs" width="100%"></p>

| Doc | For |
|---|---|
| [docs/TUTORIAL.md](docs/TUTORIAL.md) | step-by-step setup from dry recordings to production pipelines |
| [docs/JOURNEY.md](docs/JOURNEY.md) | why we moved from Base ICL to Emotion-Preserving CustomVoice + Acoustic-Anchored v4 (with real metrics) |
| [docs/PITFALLS.md](docs/PITFALLS.md) | every pitfall hit (music bleed, overfit homographs, 6 GB OOMs, mid-sentence chapter cuts, socket races, literal `"Sigh..."`) |
| [AGENTS.md](AGENTS.md) | rules and script map for AI agents |

<p><img src=".github/assets/section-notes.png" alt="06 Notes" width="100%"></p>

- Tested on Ubuntu with a GTX 1060 6 GB for **both** local LoRA training (~24 min for 8 epochs) and production inference.
- Real A/B benchmark vs. old `Base` ICL (`ep12_base`): studio voice cosine similarity **`0.9718 → 0.9902`**, pitch expressiveness (`F0 std`) **`+43%`**, dynamic vocal range **`+39%`**, `"live"` homograph accuracy **`8/8`** across seeds, and 6 ear-verified native emotes.
- Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

<p align="center">
  <img src=".github/assets/footer.png" alt="play games · make games" width="100%">
</p>
