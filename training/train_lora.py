"""Step 5: LoRA single-speaker fine-tune of Qwen3-TTS-12Hz-1.7B-Base.
Same targets as the official finetuning/sft_12hz.py (talker codec-0 + sub-talker codes 1-15), but the base is frozen
and only LoRA adapters on the talker's attention + MLP train, so it fits one 16 GB T4 in fp32. The loss is computed
here (see the NOTE below: the official script trains the model to predict 2 steps ahead). Saves fp16 adapters +
the fixed speaker embedding every --save_every epochs; --upload PUTs them to the relay (Kaggle option B)."""
import argparse, json, math, os, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import AutoConfig, get_scheduler
from peft import LoraConfig, inject_adapter_in_model, get_peft_model_state_dict
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
sys.path.insert(0, str(Path(__file__).parent))
from dataset import TTSDataset

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--train_jsonl", required=True)
ap.add_argument("--out", default="runs/lora")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--dtype", default="float32")
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--save_every", type=int, default=3)
ap.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after N micro-steps")
ap.add_argument("--upload", default="", help="base URL to PUT saved files to")
a = ap.parse_args()
dev, dt = torch.device(a.device), getattr(torch, a.dtype)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

def put(path, name):
    if not a.upload: return
    import urllib.request
    for i in range(5):
        try:
            req = urllib.request.Request(f"{a.upload}/{name}", data=Path(path).read_bytes(), method="PUT")
            urllib.request.urlopen(req, timeout=600).read(); return
        except Exception as e:
            print("upload retry", name, e, flush=True); time.sleep(10)

AutoConfig.register("qwen3_tts", Qwen3TTSConfig)
tts = Qwen3TTSModel.from_pretrained(a.base, torch_dtype=dt, attn_implementation="sdpa")
model = tts.model.to(dev)
config = AutoConfig.from_pretrained(a.base)
for p in model.parameters(): p.requires_grad_(False)
lcfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05,
                  target_modules=r".*talker.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
model = inject_adapter_in_model(lcfg, model)
for n, p in model.named_parameters():
    p.requires_grad_("lora_" in n)
    if "lora_" in n: p.data = p.data.float()
ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"trainable {ntr/1e6:.1f}M of {sum(p.numel() for p in model.parameters())/1e6:.0f}M", flush=True)

rows = [json.loads(l) for l in open(a.train_jsonl)]
base_dir = Path(a.train_jsonl).parent
for r in rows:
    r["audio"] = str(base_dir / r["audio"]); r["ref_audio"] = str(base_dir / r["ref_audio"])
ds = TTSDataset(rows, tts.processor, config)
dl = DataLoader(ds, batch_size=a.batch, shuffle=True, collate_fn=ds.collate_fn, num_workers=2)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
steps = a.epochs * math.ceil(len(dl) / a.accum)
sched = get_scheduler("cosine", optimizer=opt, num_warmup_steps=max(1, int(0.05 * steps)), num_training_steps=steps)
model.train()

spk = None
def save(tag):
    sd = {k: v.detach().to("cpu", torch.float16).contiguous() for k, v in get_peft_model_state_dict(model).items()}
    f = out / f"lora_{tag}.safetensors"; save_file(sd, str(f))
    meta = {"rank": a.rank, "alpha": a.alpha, "base": "Qwen3-TTS-12Hz-1.7B-Base", "tag": tag}
    (out / f"lora_{tag}.json").write_text(json.dumps(meta))
    put(f, f.name); put(out / f"lora_{tag}.json", f"lora_{tag}.json")
    print("saved", f.name, round(f.stat().st_size / 2**20, 1), "MB", flush=True)

t0, micro = time.time(), 0
for ep in range(a.epochs):
    tot, n = 0.0, 0
    for step, b in enumerate(dl):
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.no_grad():
            se = model.speaker_encoder(b["ref_mels"].to(dt)).detach()
        if spk is None:
            spk = se[:1].float().cpu(); save_file({"spk": spk}, str(out / "speaker.safetensors")); put(out / "speaker.safetensors", "speaker.safetensors")
        ids = b["input_ids"]
        te = model.talker.text_projection(model.talker.model.text_embedding(ids[:, :, 0])) * b["text_embedding_mask"]
        ce = model.talker.model.codec_embedding(ids[:, :, 1]) * b["codec_embedding_mask"]
        ce[:, 6, :] = se
        x = te + ce
        for i in range(1, 16):
            x = x + model.talker.code_predictor.get_input_embeddings()[i - 1](b["codec_ids"][:, :, i]) * b["codec_mask"].unsqueeze(-1)
        # NOTE: the official sft_12hz.py passes labels that are already shifted, and HF's ForCausalLMLoss
        # shifts them again (predicting 2 steps ahead). Labels are left out here and CE is computed directly.
        o = model.talker(inputs_embeds=x[:, :-1, :], attention_mask=b["attention_mask"][:, :-1], output_hidden_states=True)
        lab0 = b["codec_0_labels"][:, 1:]
        tl = F.cross_entropy(o.logits.float().reshape(-1, o.logits.shape[-1]), lab0.reshape(-1), ignore_index=-100)
        hs = o.hidden_states[0][-1][b["codec_mask"][:, 1:]]
        cids = b["codec_ids"][b["codec_mask"]]
        sl, _ = model.talker.forward_sub_talker_finetune(cids, hs)
        sub = F.cross_entropy(sl.float().reshape(-1, sl.shape[-1]), cids[:, 1:].reshape(-1))
        o.loss = tl
        loss = tl + sub
        (loss / a.accum).backward()
        if (step + 1) % a.accum == 0 or step + 1 == len(dl):
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        tot += loss.item(); n += 1; micro += 1
        if micro % 10 == 0 or micro <= 3:
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0
            print(f"ep {ep} step {step} loss {loss.item():.4f} (talker {o.loss.item():.3f} sub {sub.item():.3f}) "
                  f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s peak {mem:.1f}GB", flush=True)
        if a.max_steps and micro >= a.max_steps:
            save("smoke"); print("SMOKE OK", flush=True); sys.exit(0)
    print(f"== epoch {ep} mean loss {tot/max(n,1):.4f} {time.time()-t0:.0f}s", flush=True)
    if (ep + 1) % a.save_every == 0 or ep + 1 == a.epochs:
        save(f"ep{ep+1}")
print("TRAIN DONE", flush=True)
