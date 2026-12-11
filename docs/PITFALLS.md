# Pitfalls

Every one of these actually happened in production. Each entry explains what you see, why it happens, and the
exact fix built into this repo.

---

## Data & Training

**Faint haze, metallic shimmer, or synth trace baked into the voice**
- Cause: training clips came from YouTube videos separated with `demucs`/`htdemucs`. Even barely audible
  background music residue or vocal-separator phasing gets memorized by the LoRA.
- Fix: train **only** on 100% dry studio mic recordings (e.g. an isolated OBS mic track, zero background
  music, zero separator processing).

**Fine-tuned voice sounds flat, refuses to laugh/whisper, or mispronounces homographs (`"live"` → `/lɪv/`)**
- Cause: fine-tuning `Base` (or fine-tuning `CustomVoice` on neutral speech alone for too many epochs) causes
  catastrophic forgetting of Qwen's native emotional range and contextual English pronunciation.
- Fix: fine-tune `Qwen3-TTS-12Hz-1.7B-CustomVoice` gently (`lr=2.5e-5`, `8 epochs`) with ~24% native
  `CustomVoice` emotional anchor clips (`training/make_anchors.py`, `--anchor_repeat 2`) and a norm-15 ECAPA
  warm-start for speaker row `3000`.

**CUDA out of memory when training `CustomVoice` LoRA on a 6 GB GPU**
- Cause: computing the 15-codebook sub-talker loss across an entire utterance in one tensor allocates gigabytes
  of activation memory in fp32.
- Fix: `training/train_lora.py` chunks the sub-talker forward/loss into **24-frame blocks** with gradient
  checkpointing enabled, fitting full fp32 LoRA + speaker-row training into **~5.7 GB peak VRAM**.

**First talker loss around 10 instead of ~1.2–2.5**
- Cause: the official Qwen fine-tune script shifts the labels, and the model shifts them again internally,
  training it to predict two steps ahead (output is babble).
- Fix: use `training/train_lora.py`, which passes unshifted labels.

**Merged model sounds like a native speaker or ignores your voice**
- Cause: PEFT LoRA key names differ from model keys so pairs were silently skipped, OR speaker row `3000`
  (`spk_epN.safetensors`) was not injected / registered in `config.json`.
- Fix: `training/merge_lora.py` asserts all `231` LoRA pairs match and injects `spk_epN.safetensors` at row
  `3000` while preserving all native speakers.

**Merged model fails to decode audio**
- Cause: `speech_tokenizer/` (the 12 Hz codec) was not copied into the merged folder.
- Fix: `training/merge_lora.py` copies `speech_tokenizer/` automatically. Verify `speech_tokenizer/model.safetensors`
  exists.

**Later epochs stop speaking after ~12 s**
- Cause: every training clip was under 14 s, so high epochs overfit to clip length.
- Fix: stick to ~6–8 epochs with `lr=2.5e-5`, and read in sentence-aligned chunks (`qwen_vo.py`, `MAX_WORDS=52`).

---

## Inference, Emotes & Continuity

**Adjacent sentences sound like "two different recordings" (mic/room shift between chunks)**
- Cause: in pure `CustomVoice` mode, every chunk samples an independent latent mic distance and room warmth.
  Similarly, a 30–60 s Short can subtly shift timbre halfway through (`0:17` drift).
- Fix: **Acoustic-Anchored `v4` Continuation** (`QWEN_ANCHOR=1`). Untagged narration chunks condition on ONE
  golden 10–15 s studio anchor (`ref_code` + speaker row `3000` + `instruct_ids`, decoded jointly by
  `speech_tokenizer` and sliced cleanly) at calm studio sampling (`0.80 / 0.92 / 0.75`). Ranking/Hype Shorts
  dynamically anchor to their first clean untagged line (`_run_anchor.pt`).

**`[sigh]` speaks the literal word *"sigh"* aloud instead of exhaling**
- Cause: passing literal `"Sigh..."` as text makes Qwen pronounce `"sigh"` as an English word.
- Fix: `qwen_vo.py` maps `[sigh]` to `"Hhh..."` + an audible exhale `instruct` (and drops the studio anchor
  for that chunk so the exhale is unconstrained). Same for `[laugh]` (`"Hahaha—"`), `[chuckle]` (`", haha, "`),
  `[gasp]` (`"Whoa—"`), and `[scoff]` (`"Hah, "`).

**Whispers sound artificially loud or flat**
- Cause: uniform per-chunk RMS normalization (`-20 dBFS`) boosts a quiet breathy whisper up to normal speaking
  loudness, ruining the intimate effect.
- Fix: `qwen_vo.py` detects `[whisper]` chunks and targets `-23.5 dBFS` active RMS instead of `-20 dBFS`.

**Whispers, breaths, and laugh tails sound hollow or underwater**
- Cause: aggressive spectral denoising (`afftdn`) in the mastering chain mistakes soft unvoiced air (breaths,
  whispers, `/h/`, `/s/`) for background noise and strips it out.
- Fix: `master_voice()` in `v4` removes `afftdn` completely — using only a clean `70 Hz` HPF, gentle SM7B EQ
  (`+1.0 dB @ 160 Hz`, `+0.8 dB @ 3.2 kHz`, `-0.8 dB @ 7 kHz`), soft `1.6:1` glue compression, linear `-16 LUFS`
  gain, and `-1.5 dBFS` true-peak limiter.

**Anchored chunks stutter or alter the first word**
- Cause: `QWEN_ANCHOR_TXT` does not match what `QWEN_ANCHOR_WAV` actually says word-for-word.
- Fix: listen to `ref/studio_anchor.wav` and verify `ref/studio_anchor.txt` verbatim.

**Full episode has an awkward robotic pause mid-sentence (e.g. at `0:46`)**
- Cause: upstream multi-chapter script slicing split chapters by approximate word count instead of sentence
  endings, inserting a `1.0 s` inter-chapter pause right in the middle of a sentence.
- Fix: snap every chapter boundary strictly to a sentence end (`.`, `!`, `?`, `."`), verify 100% word
  conservation across chapters, and tighten inter-chapter pauses to `0.55–0.65 s`.

**Chunks end mid-word even when length check passes**
- Cause: Qwen occasionally stops while the final syllable is still ringing.
- Fix: `clipped()` rejects takes whose final `20 ms` stays above `-45 dBFS`; `release()` applies a gentle tail
  fade; `declick_tail()` requires `>= 80 ms` of dead silence (`<= -55 dBFS`) before a `<= 20 ms` pop so stop
  consonants (like `"Calabar"` → `"-bar"`) are never chopped.

**Trailing mouth-click / codec pop gets loud after normalization**
- Cause: ffmpeg's 1-pass `loudnorm` uses dynamic AGC that pumps quiet trailing breaths/pops, and
  `silenceremove` stacks with downstream gates to clip soft endings.
- Fix: `master_voice()` uses two-step **linear** `ebur128` gain to `-16 LUFS` + `alimiter=0.84` and never runs
  `silenceremove`.

---

## Whisper QC & Text Normalization

**Accented names (`djé`, `Fodéba`), decades (`1950s`), numbers, or units fail `word_check()` on clean audio**
- Cause: Whisper transcribes `"nineteen fifties"` as `"1950s"`, `"three hundred thousand kilometres"` as
  `"300,000 km"`, or drops diacritics on African/European names.
- Fix: `v4` `word_check()` applies `NFKD` accent stripping, expands decades (`1920s`–`2090s`), numbers up to
  trillions, decimals, and common units (`km`, `km²`, `km/s`, `°C`, `GB`, `%`), and ignores benign emote filler
  tokens (`ha`, `haha`, `hhh`, `whoa`, `hah`).

**A cut-off or dropped proper noun silently passes `word_check()`**
- Cause: blindly skipping all capitalized words lets truncated final names slip through.
- Fix: `word_check()` never skips deletions (`op == "delete"`), and replaced proper nouns require `>= 0.50`
  similarity (`>= 0.65` on the final word of a chunk).

**`[laugh]` or `[whisper]` shows up in subtitles or fails downstream QC**
- Cause: downstream subtitle generators or QC scripts didn't strip inline emote tags from the script text.
- Fix: strip `\[[a-zA-Z]+(?:[- ][a-zA-Z]+)?\]` (or import `qwen_vo.strip_tags`) before captioning and Whisper QC.

**The same unusual word fails every re-read**
- Cause: pronunciation ambiguity, not bad luck.
- Fix: respell the word phonetically in the TTS text only (keeping real spelling in captions/titles) and pass
  `"must": {"spoken": ["accepted_form"]}` in `in.json`.

---

## Shared 6 GB GPU & Server Operations

**CUDA OOM mid-generation even though Whisper was stopped before Qwen started**
- Cause: Whisper was configured with **systemd socket activation** (`whisper-server.socket`). Another
  background job on the server made an HTTP request to Whisper mid-round, systemd silently respawned
  `whisper-server.service` onto the GPU, and Qwen ran out of VRAM.
- Fix: set `WHISPER_SOCKET` (and `WHISPER_PROXY_SERVICE` if used) in `config.env`. `qwen_vo.py` stops the
  socket + proxy + service before Qwen rounds and always restarts `WHISPER_SOCKET` in `finally:`.

**Downstream pipeline QC fails with `Expecting value: line 1 column 1` / Connection Refused**
- Cause: another channel paused `WHISPER_SOCKET` while running a Qwen generation round right when this
  pipeline's QC called Whisper.
- Fix: wrap downstream Whisper QC HTTP calls in a simple retry loop (e.g. 8 attempts × 20 s sleep) so QC waits
  patiently for the active Qwen round to finish and restart Whisper.

**The whole 16 GB server gets OOM-killed between rounds**
- Cause: parking a 4 GB PyTorch model in CPU RAM while Whisper loads exhausts system RAM, or leaving CUDA
  allocations cached across rounds inside one long-lived Python process.
- Fix: `qwen_vo.py` runs each Qwen generation round inside a **spawned child process** (`multiprocessing`
  `"spawn"`), explicitly frees tensors + calls `torch.cuda.empty_cache()`, and exits — giving 100% of GPU
  and host RAM back before Whisper checks the round. Failed workers retry up to 3× after `wait_vram()`.

**Your SSH session dies when stopping a runaway job**
- Cause: `pkill -f` or `pgrep -f` over SSH matches the SSH command line itself.
- Fix: inspect/kill by PID using a script or `systemctl`, never `pkill -f` inline over SSH.
