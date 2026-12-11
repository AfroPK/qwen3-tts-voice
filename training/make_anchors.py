"""Step 4b: Generate native CustomVoice emotion-preservation anchors + compute your norm-15 studio speaker centroid.

Why this exists:
- Fine-tuning CustomVoice on neutral speech alone causes catastrophic forgetting of native laughs, sighs, whispers,
  gasps, and emotional range. Mixing ~20-25% native CustomVoice speaker clips (e.g. `dylan`/`aiden`) into the LoRA
  dataset anchors the model's emotional control while your studio clips teach it your voice.
- Computing your studio voice's ECAPA-TDNN centroid (rescaled to norm 15.0, matching CustomVoice's native speaker
  rows) gives trainable speaker row 3000 a warm start so your identity locks in within 6-8 gentle epochs.

Usage (qwen venv):
  python training/make_anchors.py \
    --cv-dir /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
    --base-dir /path/to/Qwen3-TTS-12Hz-1.7B-Base \
    --clips-jsonl data/train.jsonl \
    --out-dir data/studio_dataset \
    --speaker myvoice
"""
import argparse, json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file
from qwen_tts import Qwen3TTSModel

ANCHOR_PROMPTS = [
    ("dylan", "Hahaha—wait, hold on! You're telling me he actually tried that and it worked?",
     "Bursting into genuine warm laughter at the start, playful amused disbelief, energetic and human."),
    ("aiden", "I honestly thought he had a master plan, haha, and then he walked straight into the glass door.",
     "Warm conversational storyteller who lets out a natural amused chuckle mid-sentence, smiling and playful."),
    ("dylan", "Listen closely... nobody in the village dared speak its true name after sundown.",
     "Very quiet, close-mic breathy suspenseful whisper, eerie slow pacing, hushed secretive tension."),
    ("aiden", "Hhh... fame brought real pride for a while, yet slowly everything sacred was stripped away.",
     "Start with a deep, audible, weary exhale sigh; speak slowly with warm tender regret and heartfelt emotion."),
    ("dylan", "Whoa—hold everything! Did you just see what happened in the background?!",
     "Sharp surprised gasp at the start, sudden genuine shock and animated disbelief, expressive energetic voice."),
    ("aiden", "Hah, come on—nobody in their right mind actually believed that excuse for a second.",
     "Short dry scoffing laugh at the start, playful skeptical disbelief, relaxed charismatic conversational voice."),
    ("dylan", "No way! Wait until you see number one—my jaw literally dropped to the floor!",
     "High energy, genuinely amazed and excited, punchy upbeat delivery like reacting to an unbelievable clip."),
    ("aiden", "Before a single word was spoken, the drummer struck the goatskin and every village knew the council had begun.",
     "Rich, warm, unhurried documentary storyteller by firelight, deep natural cadence."),
    ("dylan", "Audiences were stunned by the speed and power of live performances across Europe and the Americas.",
     "Engaging, vivid documentary storyteller filled with genuine awe, crisp natural phrasing."),
    ("aiden", "Millions of people live along the river where these ancient traditions still live on today.",
     "Warm, grounded documentary narrator with clear natural phrasing and calm authority."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-dir", required=True, help="Qwen3-TTS-12Hz-1.7B-CustomVoice directory")
    ap.add_argument("--base-dir", required=True, help="Qwen3-TTS-12Hz-1.7B-Base directory (for ECAPA speaker_encoder)")
    ap.add_argument("--clips-jsonl", required=True, help="JSONL of your dry studio clips: {audio, text, instruct?}")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--speaker", default="myvoice")
    ap.add_argument("--max-centroid-clips", type=int, default=80)
    a = ap.parse_args()

    out = Path(a.out_dir)
    anc_dir = out / "anchors"
    anc_dir.mkdir(parents=True, exist_ok=True)
    user_rows = [json.loads(l) for l in open(a.clips_jsonl) if l.strip()]

    # 1. Compute norm-15 ECAPA-TDNN centroid from your dry studio clips using Base speaker_encoder
    base = Qwen3TTSModel.from_pretrained(a.base_dir, device_map="cuda:0", dtype=torch.float16, attn_implementation="sdpa")
    embs = []
    for r in user_rows[: a.max_centroid_clips]:
        wav, sr = sf.read(r["audio"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(1)
        emb = base.model.extract_speaker_embedding(wav, sr)
        embs.append(emb.detach().float().cpu().squeeze(0))
    centroid = torch.stack(embs).mean(dim=0)
    norm15 = centroid * (15.0 / centroid.norm().clamp(min=1e-6))
    spk_out = out / f"{a.speaker}_studio_spk.safetensors"
    save_file({"raw": centroid, "norm15": norm15}, str(spk_out))
    print(f"Saved studio speaker centroid -> {spk_out} (raw_norm={centroid.norm():.3f}, norm15={norm15.norm():.3f})", flush=True)
    del base
    torch.cuda.empty_cache()

    # 2. Synthesize native CustomVoice emotional anchors + encode ALL clips into 12Hz speech codes
    cv = Qwen3TTSModel.from_pretrained(a.cv_dir, device_map="cuda:0", dtype=torch.float16, attn_implementation="sdpa")
    all_rows = []
    for r in user_rows:
        wav, sr = sf.read(r["audio"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(1)
        codes = cv.model.speech_tokenizer.encode(wav, sr=sr).audio_codes[0].cpu().tolist()
        all_rows.append({
            "speaker": a.speaker,
            "text": r["text"],
            "instruct": r.get("instruct", "Warm, natural, clear human studio voice."),
            "audio": r["audio"],
            "audio_codes": codes,
        })

    for idx, (spk, text, inst) in enumerate(ANCHOR_PROMPTS):
        for seed_off in (0, 100):
            torch.manual_seed(42 + idx + seed_off)
            w, sr = cv.generate_custom_voice(
                text=text, speaker=spk, language="English", instruct=inst,
                non_streaming_mode=True, max_new_tokens=360,
                temperature=0.85, top_p=0.94, subtalker_temperature=0.80,
            )
            wav = np.asarray(w[0], dtype=np.float32)
            p = anc_dir / f"anc_{idx:02d}_{seed_off}_{spk}.wav"
            sf.write(p, wav, sr, subtype="PCM_16")
            codes = cv.model.speech_tokenizer.encode(wav, sr=sr).audio_codes[0].cpu().tolist()
            all_rows.append({
                "speaker": spk, "text": text, "instruct": inst, "audio": str(p), "audio_codes": codes,
            })

    out_jsonl = out / "train_with_codes.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(all_rows)} encoded training rows ({len(user_rows)} studio + {len(all_rows)-len(user_rows)} emotion anchors) -> {out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
