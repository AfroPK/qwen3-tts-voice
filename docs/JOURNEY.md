# How it got here

This is the full story of the setup: what I tried, what broke, why I retired RVC, and how we jumped from
`Base` voice-clone LoRA (`v1–v3`) to **Emotion-Preserving `CustomVoice` LoRA + Acoustic-Anchored `v4`
Continuation** with real human emotes — all running (and training!) locally on one 6 GB GPU.
[TUTORIAL.md](TUTORIAL.md) is the short path through it.

---

## Where I started

I narrate seven automated YouTube / TikTok channels (documentaries, folk tales, science explainers, and daily
Shorts), all built on a home server with a **GTX 1060 6 GB**. Originally the voice was OmniVoice zero-shot
cloning plus an RVC model of my voice. It sounded close, but it had two deal-breakers:

- **The weights were CC-BY-NC.** Bad fit for monetized channels.
- **The accent and rhythm were not mine.** RVC converted timbre, not how I actually phrase a sentence.

Qwen3-TTS (Apache-2.0) ships a fine-tuning script, so I set out to fine-tune it on my own voice.

---

## Phase 1–2: Blind A/B rounds & retiring RVC (`Base` LoRA `ep12`)

Every major decision went through blind listening (shuffled `A.wav`, `B.wav`, `C.wav` with the key hidden):

| Round | Compared | Result |
|---|---|---|
| 4 | OmniVoice vs other zero-shot engines | OmniVoice kept |
| 6 | OmniVoice vs Qwen3-TTS zero-shot clone | OmniVoice won 3/3 — zero-shot Qwen was not enough |
| 7–8 | First LoRA checkpoints | Getting closer, but accent still drifted |
| 9 | `Base` LoRA `ep3`/`6`/`9`/`12`/`15` raw vs +RVC (OmniVoice control) | **`ep12`** won on accent & pacing; unpinned raw chunks still jumped rooms |
| 10+ | Pinned `ep12` + broadcast mastering vs `ep12` + RVC | **Pure fine-tuned Qwen won**: cleaner consonants, zero RVC slurring, faster, less VRAM — **RVC retired across every channel** |

Early training (on a free Kaggle T4, 158 clips / 12 min from old YouTube tutorial videos) taught us the core
mechanics that still power `qwen_vo.py`:

1. **Double-shift bug fix:** the official Qwen script shifted labels once and the model shifted them again
   internally (loss ~10, output babble). Fixing it dropped initial talker loss to ~1.2.
2. **Exact LoRA merge:** PEFT key names differ from model keys; `merge_lora.py` verifies all `231` pairs and
   copies `speech_tokenizer/`.
3. **Chunking + length/clip/word QC:** `ep15` cut off at ~12 s because every training clip was <14 s. Reading
   in sentence-aligned chunks, detecting mid-word cut-offs (`clipped()` > `-45 dBFS` in final 20 ms), tightening
   post-silence de-clicking (`>= 80 ms` silence so stop consonants like `"Calabar"` → `"-bar"` aren't clipped),
   and verifying every chunk with Whisper eliminated cut-offs across hundreds of production chunks.
4. **Linear `-16 LUFS` mastering:** replacing ffmpeg's 1-pass dynamic `loudnorm` (which pumped quiet trailing
   breaths and codec pops) with two-step linear `ebur128` gain + true-peak limiter stopped trailing pops cold.

---

## Phase 3: The limits of `Base` ICL (`ep12_base`)

After weeks of running `ep12_base` in production across every channel, listening closely revealed four hard
ceilings that no amount of prompt tweaking or sampling tuning could fix:

1. **English homographs broke:** `"live performances"` came out as `/lɪv/` (*"liv performances"*) instead of
   `/laɪv/`. Fifteen epochs of `Base` fine-tuning on a small, narrow dataset had partially overwritten Qwen's
   contextual pronunciation.
2. **Flat emotional range & zero native emotes:** `Base` ICL clones the prosody of its fixed reference clip.
   Asking for a genuine laugh, chuckle, sigh, whisper, gasp, or scoff produced stiff flat reads.
3. **Training-data ceiling (YouTube `demucs` artifacts):** the original dataset included clips stripped from
   YouTube videos with `demucs`. Faint spectral haze and synth/room traces lingered in the voice.
4. **Heavy `afftdn` noise reduction** in the mastering chain slightly hollowed out soft consonants and breaths.

---

## Phase 4: The `v4` Breakthrough — Emotion-Preserving `CustomVoice` LoRA + Acoustic-Anchored Continuation

Instead of patching `Base` ICL further, we rebuilt the entire voice stack from first principles:

### 1. 100% dry studio mic recordings (zero music, zero `demucs`)
We replaced the old YouTube dataset with **100% isolated dry studio mic recordings** (multi-track OBS mic
captures with natural conversational energy, laughs, and clean close-mic warmth — zero music bleed, zero
separator phasing).

### 2. Emotion-Preserving `CustomVoice` LoRA — trained locally on 6 GB VRAM
Rather than fine-tuning `Base` (which has no `instruct` control), we fine-tuned **`Qwen3-TTS-12Hz-1.7B-CustomVoice`**
directly — preserving `non_streaming_mode=True` and `instruct_ids`:

- **Warm-started speaker row `3000`:** computed the ECAPA-TDNN centroid of our dry studio clips using `Base`'s
  `speaker_encoder`, rescaled to `norm = 15.0` (matching `CustomVoice`'s native speakers), and injected it as a
  trainable embedding at codec row `3000` (`lr=4e-4`) while preserving all 9 native speakers.
- **~24% Native Emotion Anchors (`make_anchors.py`):** mixed 20 native `CustomVoice` emotional anchor clips
  (`dylan` / `aiden` laughing, chuckling, whispering, sighing, gasping, scoffing, reacting, and reading `"live"`
  homographs, repeated `2×` per epoch) into every epoch so fine-tuning taught **our voice** without erasing
  Qwen's native emotions or English homograph intelligence.
- **Gentle LoRA (`r=16, alpha=32, lr=2.5e-5, 8 epochs`):** low enough to keep language & emotion intact, strong
  enough to lock in exact accent and vocal grain.
- **6 GB local training trick:** computing the 15-codebook sub-talker loss over full sequences blew up VRAM on
  a 6 GB card. Chunking the sub-talker forward/loss into **24-frame blocks** + gradient checkpointing kept peak
  fp32 training VRAM at **~5.7 GB** (~3 min/epoch, **~24 min total** right on the GTX 1060 — no Kaggle needed).

### 3. Real A/B benchmark (`ep12_base` ICL vs. `cv_v1` `CustomVoice` LoRA)

| Metric | Old `Base` ICL (`ep12_base`) | New `CustomVoice` LoRA (`cv_v1` `ep8`) | Delta |
|---|---|---|---|
| Studio voice cosine similarity (ECAPA) | `0.9718` | **`0.9902`** | **+0.0184** (dramatically closer to real studio mic!) |
| Pitch expressiveness (`F0 std`) | baseline | **`+43%`** | far more human melody & inflection |
| Dynamic vocal range | baseline | **`+39%`** | natural highs, lows, and emphasis |
| `"live"` homograph (`/laɪv/` vs `/lɪv/`) | frequently misread | **`8/8`** across seeds | 100% context-aware |
| Native emotes (`[laugh]`, `[chuckle]`, `[sigh]`, `[whisper]`, `[gasp]`, `[scoff]`) | unavailable | **6/6 ear-verified** | genuine human reactions |

### 4. Solving the last 1% — Acoustic-Anchored `v4` Continuation
Listening to full 10-minute episodes exposed one subtle flaw of pure `CustomVoice` mode: even with a clean
studio dataset, generating chunk `N` and chunk `N+1` independently sometimes produced a noticeable timbre or
mic-proximity shift right at the splice (*"0:59–1:00 sounds like two different recordings"*), and one Short
drifted slightly mid-clip (`0:17`).

Our **`v4` Acoustic-Anchored Continuation** solved this completely without sacrificing emotes:

- **Untagged narration chunks** feed ONE fixed 10–15 s golden studio anchor (`ref/studio_anchor.wav` + exact
  `.txt`) as `ref_code` + `ref_ids` alongside `ref_spk_embedding = codec_embedding[3000]` + `instruct_ids`
  (`non_streaming_mode=True`, calm sampling `0.80 / 0.92 / 0.75`). The speech tokenizer decodes
  `cat([ref_code, new_codes])` together and slices off the anchor cleanly, so the acoustic tail of the anchor
  sets the exact mic proximity, chest resonance, and pacing for every single chunk from `0:00` to `15:00`.
- **Ranking / Hype Shorts** dynamically anchor to their **first clean untagged line** (`_run_anchor.pt`), so
  all countdown lines (`#5 → #1`) live in one consistent high-energy session.
- **Explicit emote chunks (`[laugh]`, `[chuckle]`, `[sigh]`, `[whisper]`, `[gasp]`, `[scoff]`)**
  **automatically drop the anchor** and run pure unconstrained `CustomVoice` (`0.84 / 0.94 / 0.78`) using
  ear-verified cues (crucially, `[sigh]` injects `"Hhh..."` — never literal `"Sigh..."`, which Qwen speaks
  aloud as a word!). Whispers are RMS-capped to `-23.5 dB` so they stay intimate.

### 5. Flowing narration & transparent SM7B mastering
- **Removed `afftdn`** from `master_voice()`: our studio model produces clean audio natively; removing spectral
  denoising immediately restored lush breath detail, crisp sibilance, and natural whisper/laugh tails.
- **52-word sentence chunks + tighter breath flow**: `MAX_WORDS = 52`, `40 ms` lead / `90 ms` tail trim,
  `140 ms` stitch gap (~`270 ms` natural breath pause), and `10 ms` / `15 ms` cosine edge fades.
- **Fixed mid-sentence chapter cuts upstream**: an audit of a jarring pause at `0:46` revealed our story
  pipeline's chapter slicer was cutting scripts mid-sentence right before a `1.0 s` chapter pause. Snapping
  chapter cuts strictly to sentence endings and tightening chapter pauses to `0.55–0.65 s` made full 10-minute
  episodes read like one unbroken studio take.

### 6. Bulletproof 6 GB GPU sharing
- **Spawned worker per round:** each Qwen generation round runs inside a `multiprocessing.get_context("spawn")`
  child process. When the round finishes, the process exits and NVIDIA/CUDA reclaims **100% of VRAM** cleanly
  before Whisper starts — zero memory fragmentation, zero RAM swap OOMs.
- **Systemd socket guard:** on a multi-service box where Whisper runs via systemd socket activation, another
  background pipeline hitting Whisper mid-generation would silently respawn it and trigger CUDA OOM in Qwen.
  `qwen_vo.py` now pauses `WHISPER_SOCKET` (plus proxy/service) during Qwen GPU rounds, always restores it in
  `finally:`, and downstream QC scripts retry Whisper gracefully while a Qwen round is active.

---

## Licences

| Part | Licence |
|---|---|
| Qwen3-TTS code and weights (`CustomVoice` + `Base`) | Apache-2.0 |
| This repo | Apache-2.0 |
| faster-whisper | MIT |

*(Applio / RVC and OmniVoice were part of early experiments and have both been retired; neither is used here.)*

Your voice data and models are yours: keep them out of git (`.gitignore` already does).
