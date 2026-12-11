# Tutorial: your own expressive voice with Qwen3-TTS (v4)

From **100% dry studio mic recordings** to a broadcast-ready narrator that sounds genuinely like you — with
**real laughs, chuckles, whispers, sighs, gasps, and scoffs**, zero cross-chunk "two different recordings"
seams, Whisper word verification, and transparent SM7B mastering (no RVC, no `afftdn`, and no Kaggle required:
the entire `CustomVoice` LoRA trains locally on a **6 GB GPU in ~24 minutes**).

Every step has a **✅ Check** (what you should see) and a **⛔ Stop if** (what means something is wrong).
If you are an AI agent following this: do the steps in order, run every check, and stop and report at any
⛔ instead of improvising. Read [`AGENTS.md`](../AGENTS.md) first.

> [!IMPORTANT]
> Only clone **your own** voice, or a voice whose owner gave you clear permission. Never commit recordings,
> models, adapters, or keys: `.gitignore` already blocks them.

---

## 0. What you need

| | Minimum | What I used |
|---|---|---|
| GPU (training **and** inference) | NVIDIA, 6 GB VRAM | GTX 1060 6 GB (Pascal: fp32 LoRA training ~5.7 GB peak, fp16 inference ~4.5 GB) |
| RAM | 16 GB | 16 GB |
| Disk | ~20 GB | `CustomVoice` (4.3 GB) + `Base` (4.3 GB, for ECAPA encoder) + merged model (4.3 GB) |
| OS | Linux (Windows works for recording/prep) | Ubuntu, Python 3.12 |
| Tools | ffmpeg, git, an OpenAI-compatible Whisper server (step 8) | faster-whisper-server / CrispASR (`large-v3-turbo`) |

Time: recording / isolating dry mic clips ~30–60 min, anchor prep ~3 min, local 6 GB LoRA training ~24 min,
studio anchor selection ~10 min.

---

## 1. Gather 100% dry studio recordings of your voice

- **15–20 minutes** of **only** your voice from a clean, dry microphone track (for example, an isolated OBS
  multi-track mic recording, podcast raw track, or fresh dry voice-over).
- **Zero background music, zero game/video bleed, zero other speakers, zero heavy room reverb.** Do **not**
  use YouTube downloads separated with `demucs`/`htdemucs` — even tiny synth bleed or phase artifacts bake
  into the LoRA and degrade voice clarity.
- Natural conversational variety helps! Include relaxed storytelling, genuine enthusiasm, dry humor, and
  natural pauses — the fine-tune absorbs your cadence and energy.
- Put your raw files in one folder, e.g. `recordings/` (`wav`, `flac`, `m4a`, or `mp3`), and cut one clean
  8–12 s sample as `my_ref.wav` (needed only by `make_dataset.py`).

✅ Check: `ffprobe` plays every file cleanly; soloed on headphones, you hear **only** your dry voice.
⛔ Stop if: you hear faint music, co-host bleed, or robotic vocal-separator artifacts underneath your voice.

---

## 2. Set up the Qwen venv and download the two base models

```bash
python3.12 -m venv ~/qwen-venv && . ~/qwen-venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 1. CustomVoice (the model we fine-tune and deploy — retains native emotions + instruct control)
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local-dir models/Qwen3-TTS-12Hz-1.7B-CustomVoice

# 2. Base (used only once in step 4 for its ECAPA-TDNN speaker_encoder to warm-start speaker row 3000)
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir models/Qwen3-TTS-12Hz-1.7B-Base
```

✅ Check: `python -c "import qwen_tts, peft, torch; print(torch.cuda.is_available())"` prints `True`.
Warnings about SoX and `flash-attn` are harmless.

---

## 3. Slice and transcribe your dry studio clips

```bash
python training/make_dataset.py --src recordings/ --ref my_ref.wav --out data/
```

It transcribes with Whisper (word timestamps), cuts **2–14 s** sentence-sized clips at pauses, drops clips
with odd speaking rates or low signal, and writes `data/train.jsonl` + `data/wavs/`.

*(Optional: if you want to label speaking styles per clip, you can add an `"instruct"` field to rows in
`data/train.jsonl`, e.g. `"Warm, natural, clear human studio voice."` or `"Animated, amused conversational
reaction."` — `make_anchors.py` preserves it and defaults any missing rows cleanly.)*

✅ Check: you keep **~80–160 clean clips** (aim for 10–18 minutes of pure dry speech) and sample texts in
`data/train.jsonl` are properly punctuated sentences.
⛔ Stop if: fewer than ~60 clips survive, or transcripts lack punctuation (pass `--prompt` in your style).

---

## 4. Build the studio ECAPA centroid + native emotion anchors + 12 Hz codes

Why we mix in **native emotion anchors**: fine-tuning `CustomVoice` on neutral studio clips alone causes
catastrophic forgetting — the model loses its built-in laughs, sighs, whispers, gasps, and English homograph
context (`"live"` `/laɪv/` vs `/lɪv/`). Mixing ~24% native `CustomVoice` emotional anchor clips (`dylan` /
`aiden`, repeated twice per epoch) locks Qwen's native emotional range in place while your dry studio clips
teach it **your** exact voice at codec row `3000`.

```bash
python training/make_anchors.py \
  --cv-dir models/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --base-dir models/Qwen3-TTS-12Hz-1.7B-Base \
  --clips-jsonl data/train.jsonl \
  --out-dir data/studio_dataset \
  --speaker myvoice
```

What this produces inside `data/studio_dataset/`:
1. `myvoice_studio_spk.safetensors`: your studio voice's ECAPA-TDNN centroid (`raw` + `norm15`, rescaled to
   norm `15.0` to match `CustomVoice`'s native speaker rows).
2. `anchors/*.wav`: 20 native `CustomVoice` emotional anchor clips covering laughs, chuckles, whispers, sighs,
   gasps, scoffs, hype excitement, solemn storytelling, and `"live"` homographs.
3. `train_with_codes.jsonl`: all studio + anchor clips encoded into 12 Hz 16-codebook speech tokens.

✅ Check: prints `Saved studio speaker centroid -> ... (norm15=15.000)` and `Wrote N encoded training rows
(X studio + 20 emotion anchors) -> data/studio_dataset/train_with_codes.jsonl`.
⛔ Stop if: `norm15` is `0.000` or any studio wav fails to load.

---

## 5. Train the Emotion-Preserving `CustomVoice` LoRA (locally on 6 GB GPU!)

No cloud rental or Kaggle upload needed — `training/train_lora.py` uses **24-frame chunked sub-talker loss**
plus gradient checkpointing, fitting full fp32 LoRA training inside **~5.7 GB VRAM** (~3 minutes per epoch on
a GTX 1060, ~24 minutes total for 8 epochs):

```bash
python training/train_lora.py \
  --base models/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --train_jsonl data/studio_dataset/train_with_codes.jsonl \
  --spk_init data/studio_dataset/myvoice_studio_spk.safetensors \
  --speaker myvoice \
  --out runs/cv_lora_v1 \
  --epochs 8 --save_every 2
```

*(If another process like Whisper holds VRAM on your box, stop it while training, then restart it afterward.
You can also run the exact same command on a T4 / 16 GB+ GPU — it runs even faster.)*

What it trains:
- **LoRA `r=16, alpha=32`** (`231` target modules across talker attention + MLP, `lr=2.5e-5` cosine) — gentle
  enough to learn your accent, timbre, and cadence without destroying `CustomVoice`'s emotional control.
- **Trainable speaker embedding row `3000`** (`lr=4e-4`), initialized from `norm15` of your studio ECAPA
  centroid, trained in true `non_streaming_mode=True` with `instruct_ids` intact.
- Native emotion anchors are repeated (`--anchor_repeat 2`, ~24% of every epoch) so native speakers and emote
  directions never drift.

✅ Check the log:
- First epoch `talker` loss around **1.5–2.5** (NOT ~10 — `train_lora.py` avoids the official double-shift bug).
- Saves `runs/cv_lora_v1/lora_ep2.safetensors`, `ep4`, `ep6`, `ep8` alongside matching `spk_epN.safetensors`.
- Peak VRAM stays around **~5.7 GB**.

⛔ Stop if: first talker loss is ~10, or `spk_norm` explodes above ~25 (check `--spk_lr` and `norm15` init).

---

## 6. Merge the adapter + speaker row into `CustomVoice`

Merge epochs 6 and 8 (or all saved checkpoints) to compare by ear:

```bash
for e in 6 8; do
  python training/merge_lora.py runs/cv_lora_v1/lora_ep$e.safetensors models/myvoice-cv-ep$e \
    --base models/Qwen3-TTS-12Hz-1.7B-CustomVoice \
    --speaker myvoice
done
```

`merge_lora.py` automatically finds `spk_epN.safetensors` beside the LoRA file, injects your trained speaker
vector at codec row `3000`, registers `"myvoice"` in `config.json` **while keeping all 9 native speakers
intact**, verifies all `231` LoRA pairs merged cleanly, and copies `speech_tokenizer/`.

✅ Check: prints `merged 231 LoRA pairs (scale 2.0)` and `registered speaker 'myvoice' at row 3000`, and
`models/myvoice-cv-ep8/speech_tokenizer/model.safetensors` exists. Delete the losing epoch folder after step 7.

---

## 7. Pick the winning epoch & one golden studio anchor (`QWEN_ANCHOR_WAV`)

Why an **Acoustic Anchor** matters: even with a clean `CustomVoice` fine-tune, generating chunk 1, chunk 2,
and chunk 3 independently lets each chunk sample a slightly different latent mic proximity or room warmth —
so adjacent sentences can occasionally sound like "two different recordings."

In **`v4` Acoustic-Anchored Continuation**, untagged narration chunks condition on **one fixed 10–15 s
golden take** of your fine-tuned voice (`ref_code` + speaker row `3000` + `instruct_ids`, decoded jointly by
`speech_tokenizer` and sliced cleanly). Every chunk from `0:00` to `15:00` locks to the exact same mic,
resonance, and tempo — while any chunk containing an emote tag (`[laugh]`, `[whisper]`, `[sigh]`, `[gasp]`,
`[scoff]`) **automatically drops the anchor** so emotes fire with full freedom!

Generate 5 candidate anchors from your winning epoch (usually `ep8`, audition `ep6` vs `ep8` first if unsure):

```bash
python inference/pin_candidates.py \
  --model models/myvoice-cv-ep8 \
  --speaker myvoice \
  --style documentary \
  --out anchors/
```

Listen on headphones to `anchors/anchor_1.wav` ... `anchor_5.wav`. Pick the single warmest, clearest, most
natural studio take (no harsh breaths, steady pacing, sounds 100% like you on a good mic day), verify the text
matches word-for-word, and save it:

```bash
mkdir -p ref
cp anchors/anchor_2.wav ref/studio_anchor.wav
cp anchors/anchor_2.txt ref/studio_anchor.txt
```

✅ Check: `ref/studio_anchor.wav` is 10–15 s long, warm and clean, and `ref/studio_anchor.txt` matches every
single spoken word verbatim.
⛔ Stop if: `studio_anchor.txt` differs by even one word from what the wav says (mismatch causes stuttered
starts on anchored chunks).

---

## 8. Read text with native emotes & transparent studio mastering

Configure your environment once:

```bash
cp config.example.env config.env      # set QWEN_PY, QWEN_MODEL, QWEN_ANCHOR_WAV/TXT, WHISPER_URL
set -a; . ./config.env; set +a
```

Quick single-line tests (including inline native emotes!):

```bash
python inference/say.py "Audiences were stunned by the speed and power of live performances across the world." out_doc.wav --style documentary
python inference/say.py "[laugh] Wait, hold on! You're telling me he actually parked on the roof?!" out_laugh.wav --style hype
python inference/say.py "[whisper] Nobody in the valley dared speak its true name after sundown." out_whisper.wav --style story
python inference/say.py "[sigh] Fame brought pride for a while, yet slowly everything sacred slipped away." out_sigh.wav --style story
```

For full multi-chapter narrations, pass a JSON list to `qwen_vo.py`:

```bash
echo '[{"id": "ch01", "text": "...entire chapter, optionally with [whisper] / [sigh] / [chuckle] tags..."}]' > in.json
$QWEN_PY inference/qwen_vo.py in.json out/ \
  --model "$QWEN_MODEL" --speaker "$QWEN_SPEAKER" --style documentary \
  --anchor-wav "$QWEN_ANCHOR_WAV" --anchor-txt "$QWEN_ANCHOR_TXT"
```

### Supported styles & inline emote tags

- **Styles (`--style`):** `story` (warm fireside storyteller), `documentary` (vivid historical narrator),
  `science` (awe-struck explainer), `ranking` (wry charismatic host), `hype` (high-energy reactions).
- **Inline emote tags:**
  - `[laugh]` → `"Hahaha—"` + genuine warm laughter instruct
  - `[chuckle]` → `", haha, "` + amused smiling chuckle instruct
  - `[sigh]` → `"Hhh..."` + audible weary exhale instruct *(never passes literal `"Sigh..."`, which Qwen speaks aloud!)*
  - `[whisper]` → close-mic breathy whisper instruct (automatically RMS-capped to `-23.5 dB` so whispers stay intimate instead of getting boosted to shouting loudness)
  - `[gasp]` → `"Whoa—"` + sharp surprised gasp instruct
  - `[scoff]` → `"Hah, "` + dry playful scoffing laugh instruct
  - `[excited]`, `[solemn]`, `[warm]` → tone-only shifts without vocalized interjections

*(Tip: for `ranking` and `hype` Shorts, `qwen_vo.py` automatically creates a dynamic session anchor from the
first clean untagged line of the script so countdown items `#5 → #1` share one cohesive room while emotes
still pop freely.)*

### What `qwen_vo.py` does automatically

1. **Flowing sentence chunks**: up to **52 words** per chunk, split cleanly on sentence boundaries, trimmed
   with `40 ms` lead / `90 ms` tail breath margins, and stitched with `140 ms` gap (~`270 ms` natural human
   breath) + `10 ms`/`15 ms` cosine edge fades.
2. **Dual-mode generation**:
   - Untagged narration → **Acoustic-Anchored Continuation** (`ref_code` + speaker row `3000` + `instruct_ids`,
     `0.80 / 0.92 / 0.75`).
   - Tagged emotes → **Unconstrained `CustomVoice`** (`0.84 / 0.94 / 0.78`).
3. **Mid-word cut-off & length protection**: re-reads chunks outside expected duration or still ringing above
   `-45 dBFS` in the final `20 ms`; applies a gentle release fade and a strict post-silence de-clicker
   (`>= 80 ms` silence before a `<= 20 ms` pop, never clipping stop consonants).
4. **Spawned VRAM isolation + socket guard**: every Qwen round runs in a `spawn` child process so PyTorch and
   CUDA release **100% of VRAM** the instant the round finishes. If `WHISPER_SOCKET` / `WHISPER_SERVICE` are
   configured, socket activation is paused during Qwen rounds (so background jobs can't respawn Whisper mid-load)
   and always restored in `finally:`. Worker crashes/OOMs retry up to 3× after waiting for free VRAM.
5. **Whisper QC (`word_check`)**: strips `[...]` emote tags before diffing, normalizes Unicode accents
   (`NFKD`, e.g. `djé` / `Fodéba`), decades (`1950s` → `nineteen fifties`), large numbers up to trillions,
   decimals, and units (`km`, `km²`, `°C`, `GB`, `%`), tolerates emote filler sounds (`ha`/`haha`/`hhh`/`whoa`),
   and strictly catches dropped words or mangled proper nouns.
6. **Transparent SM7B mastering (`QWEN_MASTER=1`)**: levels active speech per chunk (`-20 dBFS`, whispers
   `-23.5 dBFS`), then applies a transparent broadcast chain with **NO `afftdn`** (gentle `70 Hz` HPF, warm
   `160 Hz` + airy `3.2 kHz` + `-0.8 dB @ 7 kHz` EQ, soft `1.6:1` glue compression, two-step **linear**
   `ebur128` gain to `-16 LUFS`, and `-1.5 dBFS` true-peak limiter). Breaths, whispers, and laugh tails stay
   lush and natural.

✅ Check: final log line reads `DONE chunks N | length re-reads ... | word re-reads ... | still flagged 0`.
⛔ Stop if: the exact same word fails all 3 rounds — see step 10 (pronunciation respelling).

---

## 9. Plug it into your production pipelines

```python
import shutil, sys
sys.path.insert(0, "/path/to/qwen3-tts-voice/inference")
import qwen_engine

if qwen_engine.enabled():
    got = qwen_engine.read(
        [
            {"id": "ch01", "text": ch1},
            {"id": "ch02", "text": ch2},
        ],
        work_dir,
        timeout=budget_s,
        style="documentary",   # story | documentary | science | ranking | hype
        accept_flawed=True,    # keep best Qwen take if a stubborn name stayed flagged
    )
    for cid, wav in got.items():
        if wav:
            shutil.copyfile(wav, final[cid])
```

### Three pipeline rules that matter in production

1. **Always strip `[...]` tags before captions and QC**: captions, SRT alignment, and downstream Whisper
   validators should strip `\[[a-zA-Z]+(?:[- ][a-zA-Z]+)?\]` so `[whisper]` or `[laugh]` never appears on
   screen or triggers a missing-word failure.
2. **Never slice multi-chapter scripts mid-sentence**: when splitting one script across visual chapters,
   always snap chapter cuts to a real sentence ending (`.`, `!`, `?`, `."`, etc.) and keep inter-chapter
   pauses tight (`0.55–0.65 s`). Slicing mid-sentence before a chapter pause makes even perfect TTS sound
   robotic and disconnected.
3. **Retry Whisper in downstream QC scripts**: on a shared 6 GB GPU box, if another channel pauses
   `WHISPER_SOCKET` while running Qwen, downstream Whisper QC checks should retry a few times (e.g. 8 attempts
   × 20 s) instead of failing immediately on connection refused / empty JSON.

---

## 10. Pronunciation of names, foreign terms, and made-up words

Keep the real spelling in titles, descriptions, and captions, and send a phonetic spelling only to TTS (with
`"must"` if you want Whisper to verify it strictly):

```python
PRONOUNCE = {"Adet": "Ah-det", "Memeclopedia": "Meem-clo-peedia"}
MUST = {"Meem-clo-peedia": ["memeclopedia", "memeklopedia"]}
for written, spoken in PRONOUNCE.items():
    text = re.sub(rf"\b{re.escape(written)}\b", spoken, text)
# pass {"id": "vo_01", "text": text, "must": MUST} to qwen_engine.read()
```

Test 2–3 spellings with `inference/say.py` and judge by ear. Note that with Emotion-Preserving `CustomVoice`
LoRA (`v4`), standard English homographs like `"live"` (`/laɪv/` in *"live performances"* vs `/lɪv/` in
*"where people live"*) now resolve accurately straight from context without manual respelling.

---

## 11. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Adjacent sentences sound like two different recordings | Un-anchored `CustomVoice` sampled different latent rooms | Enable `QWEN_ANCHOR=1` + `QWEN_ANCHOR_WAV`/`TXT` (step 7) |
| `[sigh]` literally says the word *"sigh"* aloud | Literal `"Sigh..."` passed as text | Use `[sigh]` in `qwen_vo.py` (`"Hhh..."` + exhale instruct) |
| Whispers or breaths sound hollow / metallic | `afftdn` spectral denoising eating soft consonants | Fixed in `v4`: `afftdn` removed from `master_voice()` |
| Faint synth hum or hazy voice quality | Training clips came from `demucs`-separated YouTube audio | Retrain on 100% dry studio mic recordings (step 1) |
| `"live"` or other homographs mispronounced | Overfit `Base` LoRA without emotion/text anchors | Use `CustomVoice` LoRA + `make_anchors.py` (steps 4–5) |
| 6 GB GPU OOM during `train_lora.py` | Full-sequence sub-talker logits blow up VRAM | Fixed in `train_lora.py`: 24-frame chunked sub-talker (~5.7 GB peak) |
| CUDA OOM mid-generation on shared 6 GB box | Another service triggered `whisper-server.socket` during Qwen | Set `WHISPER_SOCKET` in `config.env`; `qwen_vo.py` pauses & restores it |
| Robotic pause in the middle of a sentence | Upstream script sliced chapters on word count, not sentence ends | Snap chapter boundaries to `.`/`!`/`?` and use `0.55–0.65 s` gaps |
| Accented names (`djé`/`Fodéba`) or `1950s` fail QC | Naive ASCII diffing without accent/decade expansion | Fixed in `v4` `word_check()` (NFKD accent strip + decade expansion) |
| Word cuts off mid-syllable at chunk end | Qwen stopped mid-sound | `clipped()` + `release()` + `declick_tail()` in `qwen_vo.py` |
| First talker loss ~10 during training | Double-shifted labels in the official Qwen script | Use `training/train_lora.py` |
| Merged model can't decode audio | `speech_tokenizer/` not copied | Use `training/merge_lora.py` |

More hard-won lessons in [PITFALLS.md](PITFALLS.md) and the full story with A/B numbers in [JOURNEY.md](JOURNEY.md).
