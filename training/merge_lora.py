"""Step 6: Merge an Emotion-Preserving CustomVoice LoRA adapter + trained speaker embedding into
Qwen3-TTS-12Hz-1.7B-CustomVoice, preserving all native speakers and adding your custom speaker at row 3000.

Usage (qwen venv):
  python training/merge_lora.py runs/cv_lora_v1/lora_ep8.safetensors models/myvoice-cv-v1 \
    --base /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice --speaker myvoice
"""
import argparse
import json
import shutil
from pathlib import Path
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("lora", help="Path to lora_epN.safetensors")
ap.add_argument("out", help="Output merged model directory")
ap.add_argument("--base", required=True, help="Path to Qwen3-TTS-12Hz-1.7B-CustomVoice")
ap.add_argument("--spk", default=None, help="Path to spk_epN.safetensors (auto-detected beside lora if omitted)")
ap.add_argument("--speaker", default="myvoice")
ap.add_argument("--row", type=int, default=3000)
a = ap.parse_args()

BASE, lora_f, out = Path(a.base), Path(a.lora), Path(a.out)
meta = json.loads(lora_f.with_suffix(".json").read_text())
scale = meta["alpha"] / meta["rank"]

if a.spk:
    spk_f = Path(a.spk)
else:
    tag = lora_f.stem.replace("lora_", "", 1)
    cand = lora_f.parent / f"spk_{tag}.safetensors"
    spk_f = cand if cand.exists() else (lora_f.parent / "speaker.safetensors")

lora = load_file(str(lora_f))
spk = load_file(str(spk_f))["spk"]
sd = load_file(str(BASE / "model.safetensors"))

n = 0
for k in [k for k in lora if k.endswith(".lora_A.weight")]:
    pre = k[:-len(".lora_A.weight")]
    wk = pre + ".weight"
    if wk not in sd:
        raise SystemExit(f"base key missing: {wk}")
    A, B = lora[k].float(), lora[pre + ".lora_B.weight"].float()
    sd[wk] = (sd[wk].float() + scale * (B @ A)).to(sd[wk].dtype)
    n += 1

emb = sd["talker.model.codec_embedding.weight"]
emb[a.row] = spk[0].to(emb.dtype)

if out.exists():
    shutil.rmtree(out)
# Skip ONLY the top-level model.safetensors; speech_tokenizer/model.safetensors MUST be copied!
shutil.copytree(BASE, out, ignore=lambda d, names: ["model.safetensors"] if Path(d) == BASE else [])
save_file(sd, str(out / "model.safetensors"))

cfg = json.loads((BASE / "config.json").read_text())
cfg["tts_model_type"] = "custom_voice"
cfg.setdefault("talker_config", {}).setdefault("spk_id", {})[a.speaker] = a.row
cfg["talker_config"].setdefault("spk_is_dialect", {})[a.speaker] = False
(out / "config.json").write_text(json.dumps(cfg, indent=2))
print(f"merged {n} LoRA pairs (scale {scale}) -> {out}  speaker '{a.speaker}' at codec row {a.row} (native speakers preserved)")
