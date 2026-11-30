"""Step 6: merge a trained LoRA adapter into the Base model and register your voice as a named speaker.

    python merge_lora.py runs/lora/lora_ep12.safetensors models/myvoice-ep12 --base models/Qwen3-TTS-12Hz-1.7B-Base --speaker myvoice

- W += (alpha/rank) * B @ A for every adapted layer (the adapter's .json next to it holds rank and alpha).
- The speaker embedding saved by train_lora.py goes into codec embedding row 3000 (the same row the official
  sft_12hz.py uses for a custom speaker), and config.json becomes tts_model_type "custom_voice" with spk_id
  {<speaker>: 3000}. Then: model.generate_custom_voice(text, speaker="<speaker>", language="English").
- Everything else from the Base folder is copied, INCLUDING speech_tokenizer/model.safetensors (an early version of
  this script skipped every file called model.safetensors and the merged model could not decode audio).
For the pinned voice-clone mode (inference/qwen_vo.py) make a second folder with the Base config: see the tutorial.
"""
import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("lora"); ap.add_argument("out")
ap.add_argument("--base", required=True)
ap.add_argument("--speaker", default="myvoice")
ap.add_argument("--row", type=int, default=3000)
a = ap.parse_args()

BASE, lora_f, out = Path(a.base), Path(a.lora), Path(a.out)
meta = json.loads(lora_f.with_suffix(".json").read_text())
scale = meta["alpha"] / meta["rank"]
lora = load_file(str(lora_f))
spk = load_file(str(lora_f.parent / "speaker.safetensors"))["spk"]
sd = load_file(str(BASE / "model.safetensors"))
n = 0
for k in [k for k in lora if k.endswith("lora_A.weight")]:
    pre = k[: -len(".lora_A.weight")]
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
# skip ONLY the top-level model.safetensors (rewritten below); speech_tokenizer/model.safetensors must be copied
shutil.copytree(BASE, out, ignore=lambda d, names: ["model.safetensors"] if Path(d) == BASE else [])
save_file(sd, str(out / "model.safetensors"))
c = json.loads((BASE / "config.json").read_text())
c["tts_model_type"] = "custom_voice"
c["talker_config"]["spk_id"] = {a.speaker: a.row}
c["talker_config"]["spk_is_dialect"] = {a.speaker: False}
(out / "config.json").write_text(json.dumps(c, indent=2))
print(f"merged {n} LoRA pairs (scale {scale}) -> {out}  speaker '{a.speaker}' at codec row {a.row}")
