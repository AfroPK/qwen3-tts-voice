# How it got here

This is the full story of the setup: what I tried, what broke, why I retired RVC, and the numbers.
[TUTORIAL.md](TUTORIAL.md) is the short path through it.

## Where I started

I narrate five automated YouTube channels (folk tales, explainers, a science channel, and daily Shorts), all
generated on a home server with a GTX 1060 6 GB. Originally the voice was OmniVoice zero-shot cloning plus an RVC
model of my voice. It sounded close, but it had two problems:

- **The weights are CC-BY-NC.** That is a bad fit for channels that might earn money.
- **The accent and rhythm were not mine.** RVC fixed the timbre but not the way I speak.

Qwen3-TTS (Apache-2.0) ships a fine-tuning script. So the plan was to fine-tune it on my own recordings — first with
RVC on top, and eventually as pure mastered Qwen3-TTS once pinning and broadcast EQ closed the timbre gap.

## Blind A/B rounds

Every decision went through blind listening. I made shuffled files A, B, C..., kept the key in a separate
file, and asked "which sounds most like me?" with no names attached.

| Round | Compared | Result |
|---|---|---|
| 4 | OmniVoice vs other zero-shot engines | OmniVoice kept |
| 6 | OmniVoice vs Qwen3-TTS zero-shot clone | OmniVoice picked for all 3 lines, so zero-shot Qwen was not enough |
| 7-8 | first fine-tune checkpoints | getting closer, but accent still drifted |
| 9 | ep3/6/9/12/15, raw and + RVC, OmniVoice hidden as a control | **ep12** won on accent and pacing; unpinned raw Qwen still jumped rooms, so RVC initially hid that |
| 10+ | pinned ep12 (raw + broadcast mastering) vs ep12 + RVC | **pinned + mastered Qwen won**: clearer consonants, zero RVC slurring, faster, and less VRAM — **RVC retired across all channels** |

## Data

- About **21 minutes** of my voice, from old tutorial videos and one new recording.
- `make_dataset.py` cut it into **158 clips (12 minutes)** of 2-14 s each, at Whisper word-timestamp pauses.
  It dropped clips with odd speaking rates or low level.
- I wrote a Whisper prompt in my own style, so the transcripts came back punctuated.

## Training

| | |
|---|---|
| Hardware | Kaggle T4 (16 GB), free tier |
| Method | LoRA r16 / alpha 32 on talker attention + MLP, **19.2 M** trainable params |
| Precision | fp32 base (the T4 has no bf16) |
| Batch | 1 x grad-accum 8 (batch 4 ran out of memory) |
| Schedule | 15 epochs, lr 1e-4 cosine, saved every 3 epochs |
| Speed | ~73 s per epoch, ~11 GB peak |
| Loss | total 7.42 → 4.57 |

Problems found along the way:

1. **Double shift.** The first run started at a talker loss of around 10. The official script shifts the
   labels itself, and the model also shifts them internally, so it was learning to predict two steps ahead.
   After removing one shift, the first loss was around 1.2.
2. **Merge skipped weights.** My first merge script missed LoRA pairs whose key names differ between PEFT and
   the model. The fixed `merge_lora.py` counts the pairs it merges (231) and refuses to write a model if any
   are missing.
3. **Missing speech tokenizer.** The merged folder needs the codec (`speech_tokenizer/`) copied, or audio
   decoding fails.
4. **Kaggle file transfer.** Kaggle has no easy way to send files back, so I used a small relay plus a
   Cloudflare quick tunnel. A named tunnel's config on the same machine captured the quick tunnel's traffic
   (404s), so `tunnel.sh` runs with an empty `--config`.

## Cut-offs: the main problem after training

With the training done, the voice sounded like me, but **ep15 stopped after 12 s** on a 173-word chapter. Every
training clip was under 14 s, and the model learned that speech ends there. ep12 did it less often, but still
sometimes.

The fixes, in order:

1. **Chunking.** Read at most 30 words at a time, cut at sentence ends, and join with short pauses (`0.18 s`).
   Cut-offs mostly stopped.
2. **Length check.** Compare each chunk's length to an expectation and re-read it with a new seed if it is
   too short or too long. The first estimate (words at 165 wpm) was wrong for short lines, so the estimate now
   also counts letters (14 per second), adds 1.2 s of slack, and keeps the closest take if no take passes.
3. **Word check.** Whisper transcribes every chunk. Missing or wrong words trigger re-reads, up to 3 takes per
   round for 3 rounds.

Result: **0 cut-offs in 144+ chunk reads**, then 9 chapters (72 chunks) with 0 chunks still flagged.

## "Different rooms", pinning, and dropping RVC

With chunking, each chunk is a separate generation. In custom-voice mode, each one picks up its own "room"
from the training data: the mic, the reverb, the level. Joined together, the chapter sounded like it was
recorded in different rooms — which is why RVC initially seemed necessary.

The real fix was **pinning**. Every chunk is generated in voice-clone mode against one fixed 8-10 s clip of the
*fine-tuned* voice (not a real recording). All chunks now match that clip. Voice clone is a Base-model feature,
so the merged weights need a folder with the Base `config.json` (symlinks plus one copied file).

Once every chunk was pinned, speaker-locked, RMS-leveled, and run through a warm SM7B broadcast EQ chain, raw
fine-tuned Qwen sounded cleaner and more natural than Qwen + RVC (no RVC slurring, no extra GPU pass, no
10-hour Applio training step). I turned RVC off across every channel and removed it from the stack.

I also generated 5 pin candidates with different energy (storytelling, hype, calm) and picked named pins:
a storytelling pin for long-form channels and a "ranking" pin with more energy for daily Shorts. Each pipeline
passes its own pin (`qwen_engine.read(..., pin=...)`), so one fine-tuned model covers every style.

## Words it gets wrong

- "tortoise" came out as something Whisper heard as "daughters" about half the time in pinned mode.
  Respelling it (tor-tus, tortiss, tor-toyz) didn't help: 3 out of 6 good for each. Best-of-3 re-reads handle it.
- Made-up words need a spoken spelling plus `"must"` verification: e.g. `"Meem-clo-peedia"` sent to the voice
  while titles and captions keep the real spelling.

## Sharing one 6 GB GPU

Problems found here:

- **OOM-kill of the whole 16 GB server.** Between rounds I moved the model to RAM so Whisper could load.
  Torch plus Whisper plus the other services ran out of RAM and the kernel killed processes.
- **VRAM deadlock.** The next attempt freed the model and waited for 4.6 GB of free VRAM before reloading. With
  the model still held by the same process, that VRAM never came free.
- **What works:** load once and keep the model on the GPU (~3.7 GB idle). Stop Whisper while generating and
  start it for the checks (~1.1 GB, it fits next to the idle model). Call `torch.cuda.empty_cache()` before the
  checks. Use a file lock so only one reader runs at a time.

## Production hardening (after weeks of live runs)

Running Qwen3-TTS daily across long-form chapters and Shorts surfaced a second layer of subtle audio edge cases that
only show up when you listen closely to hundreds of chunks:

1. **Mid-word cut-offs that still pass length check.** A scan of 561 takes found ~6-18% had audible energy running
   straight into EOF even though total duration looked fine. Adding `clipped()` (final 20 ms > `-45 dBFS` → re-read)
   and `release()` (50 ms cosine fade + `0.16 s` silence when sound still touches the final 40 ms) eliminated hard cuts.
2. **Voice drift across seeds.** Higher sampling temperatures (`0.82`) gave slightly more expressiveness but occasionally
   drifted into a deeper, slightly different voice on a single sentence. Tightening defaults to `temperature=0.72`,
   `top_p=0.88`, `subtalker_temperature=0.70`, `repetition_penalty=1.05` locked timbre across seeds while keeping natural
   inflection.
3. **Chunk-to-chunk volume & broadcast polish.** Even with one pin, individual chunks can vary by a few dB. Normalizing
   each chunk's active-speech RMS to `-20 dBFS` before stitching (with tighter `0.18 s` sentence gaps), followed by an
   SM7B-style vocal chain (`afftdn`, `highpass=80`, subtle warmth/presence/de-ess EQ, light `1.8:1` compression) and
   **linear** `ebur128` LUFS gain to `-16 LUFS` + true-peak limiter (`alimiter=0.84`), replaced RVC completely. Replacing
   1-pass `loudnorm` with linear gain also stopped AGC from pumping quiet trailing breaths or codec pops.
4. **Stop-consonant closures vs. trailing clicks.** An initial de-clicker with a 10 ms silence threshold mistook the
   natural closure before `/b/` in *"Calabar"* for a click and chopped off `"-bar"`, and `word_check()` waved it through
   because capitalized proper nouns were skipped (`"Calabar"` → `"Canada"`). Requiring `>= 80 ms` of dead silence
   (`<= -55 dBFS`) before a `<= 20 ms` pop (`< -30 dBFS`), never skipping dropped proper nouns, and enforcing `>= 0.65`
   similarity on final proper nouns fixed both permanently.
5. **Numbers, units, and Qwen-only pipelines.** Expanding `n2w()` to trillions + decimals + unit symbols (`km`, `km²`,
   `km/s`, `°C`, `GB`, `%`) stopped clean science/explainer lines from failing Whisper verification. `qwen_engine.read()`
   gained named `pin=` support and `accept_flawed=True` so every channel runs pure Qwen3-TTS with no fallback TTS.

## Speed and production

- ~2.2 s of compute per second of audio on a GTX 1060, about 160 words per minute of speech.
- Integration timings, including checks and re-reads:

  | Job | Time |
  |---|---|
  | folk tale chapter 6 | 418 s |
  | explainer chapter 1 | 367 s |
  | promo Short | 31 s |
  | science Short, 3 lines | 78 s |

- A time budget plus `--resume` means a timeout never throws away finished chunks.

## Licences

| Part | Licence |
|---|---|
| Qwen3-TTS code and weights | Apache-2.0 |
| This repo | Apache-2.0 |
| faster-whisper | MIT |

*(Applio / RVC and OmniVoice were part of early experiments and have both been retired; neither is used here.)*

Your voice data and models are yours: keep them out of git (`.gitignore` already does).
