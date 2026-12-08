<p align="center">
  <img src=".github/assets/header.png" alt="QWEN3-TTS VOICE: fine-tune · pin · master" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/%7B%20local%20ai%20%7D-D6246E?style=for-the-badge&labelColor=0B0608" alt="{ local ai }">
  <img src="https://img.shields.io/badge/Qwen3--TTS%201.7B-0B0608?style=for-the-badge&labelColor=0B0608" alt="Qwen3-TTS 1.7B">
  <img src="https://img.shields.io/badge/Linear%20-16%20LUFS-0B0608?style=for-the-badge&labelColor=0B0608" alt="Linear -16 LUFS">
  <img src="https://img.shields.io/badge/Python%203.12-0B0608?style=for-the-badge&labelColor=0B0608" alt="Python 3.12">
  <img src="https://img.shields.io/badge/status-in%20production-D6246E?style=for-the-badge&labelColor=0B0608" alt="status: in production">
</p>

<p><img src=".github/assets/section-about.png" alt="01 About" width="100%"></p>

**`{ qwen3-tts-voice }`**: everything it took to make Qwen3-TTS speak in my own voice, written as a tutorial anyone can follow.

I narrate five automated YouTube channels (long-form stories, explainers, and daily Shorts) on a home server with a
GTX 1060 6 GB — using pure fine-tuned Qwen3-TTS with no RVC pass. This repo is the whole path: 21 minutes of voice
recordings, a fixed LoRA trainer on a free Kaggle T4, pinned voice-clone inference with speaker-locked sampling,
cut-off and Whisper word checks, and a linear `-16 LUFS` broadcast vocal chain. Every step has a check, so a person
or an AI agent can follow it and know when something is wrong.

> [!IMPORTANT]
> Clone **your own** voice, or a voice whose owner said yes. This repo holds code and docs only: no recordings,
> no weights, no keys.

<p><img src=".github/assets/section-features.png" alt="02 Features" width="100%"></p>

| | Feature | What it does |
|---|---|---|
| 🎙️ | **Dataset builder** | cuts your recordings into clean, transcribed 2-14 s clips |
| 🧪 | **Fixed LoRA trainer** | Qwen's fine-tune script without the double-shift bug, fits a free Kaggle T4 |
| 🔗 | **Merge** | folds the adapter into a full model with your voice as a speaker |
| ✂️ | **No cut-offs** | reads in chunks, catches mid-word endings + tail clicks, checks length and words (including proper nouns & units) |
| 📌 | **Pinned voice** | every chunk matches one reference clip with speaker-locked sampling (`0.72 / 0.88 / 0.70`), so timbre never drifts |
| 🎚️ | **Broadcast mastering** | per-chunk active-speech RMS leveling + warm SM7B vocal EQ + linear `-16 LUFS` gain and true-peak limiter |
| 🧩 | **Pipeline engine** | one call for your pipeline, with named pins, time budget, resume, and `accept_flawed` |

<p><img src=".github/assets/section-setup.png" alt="03 Setup" width="100%"></p>

**Needs:** Linux · NVIDIA GPU with 6 GB+ · Python 3.12 · ffmpeg · a Kaggle account (free GPU) · 15-30 min of your voice

```bash
git clone https://github.com/AfroPK/qwen3-tts-voice && cd qwen3-tts-voice
python3.12 -m venv ~/qwen-venv && . ~/qwen-venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
cp config.example.env config.env
```

Then follow [**docs/TUTORIAL.md**](docs/TUTORIAL.md):

1. Record 15-30 minutes of your voice.
2. Build the dataset, then turn the clips into speech codes.
3. Train the LoRA on Kaggle, then merge every saved epoch.
4. Pick the epoch and one or more pins by ear, using blind A/B.
5. Read text with `inference/say.py` or `inference/qwen_vo.py`, then plug `qwen_engine.py` into your pipeline.

AI agents: read [AGENTS.md](AGENTS.md) first.

<p><img src=".github/assets/section-how-it-works.png" alt="04 How it works" width="100%"></p>

```
recordings ─► make_dataset ─► prep_codes ─► train_lora (Kaggle) ─► merge_lora ─► model + "myvoice" speaker
                                                                                   │
text ─► chunks (≤30 words) ─► pinned voice clone (0.72/0.88/0.70) ─► length + mid-word clip check ─► tail release
                                                                                   │
         Whisper word check (units, proper nouns, must-forms) ─► re-read bad chunks ─► per-chunk RMS leveling
                                                                                   │
                    join with 0.18 s gaps ─► SM7B EQ + linear -16 LUFS master ─► final wav
```

- **The fine-tune + pin + mastering** replaces RVC completely: it nails accent, rhythm, and studio vocal tone without a second neural model or slurred consonants.
- **Chunks** exist because the fine-tuned model learned that speech ends after ~14 s, the length of its training clips.
- **The pin** exists because each chunk otherwise picks its own "room" from the training data; named pins let one model cover both calm storytelling and high-energy Shorts.
- **The checks** exist because a chunk sometimes stops mid-word or mangles a word/proper noun. A re-read with a new seed fixes it.

<p><img src=".github/assets/section-docs.png" alt="05 Docs" width="100%"></p>

| Doc | For |
|---|---|
| [docs/TUTORIAL.md](docs/TUTORIAL.md) | every step, with checks and stop points |
| [docs/JOURNEY.md](docs/JOURNEY.md) | what I tried, what broke, why I dropped RVC, timings |
| [docs/PITFALLS.md](docs/PITFALLS.md) | every problem I hit, with cause and fix |
| [AGENTS.md](AGENTS.md) | rules and a script map for AI agents |

<p><img src=".github/assets/section-notes.png" alt="06 Notes" width="100%"></p>

- Tested on Ubuntu with a GTX 1060 6 GB (inference) and a Kaggle T4 (training). Speed: ~2.2 s of compute per second of audio.
- English only so far (`--language` is passed through; other languages untested).
- `training/dataset.py` and the base of `training/train_lora.py` come from [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache-2.0).
- Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

<p align="center">
  <img src=".github/assets/footer.png" alt="play games · make games" width="100%">
</p>
