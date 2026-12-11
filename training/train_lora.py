"""Step 5: Emotion-Preserving CustomVoice LoRA + Speaker Embedding trainer for Qwen3-TTS-12Hz-1.7B-CustomVoice.

Fits comfortably on a 6 GB GPU (e.g. GTX 1060, ~4.6-5.7 GB peak VRAM, ~24 min for 8 epochs) OR a free Kaggle T4
using fp16 frozen base + fp32 LoRA + fp32 trainable speaker embedding + gradient checkpointing + 24-frame chunked
sub-talker + exact non_streaming_mode=True CustomVoice prefill alignment (with instruct_ids!).

Key improvements over Base-model ICL fine-tuning:
- Preserves native `instruct` emotional control (laughs, chuckles, whispers, sighs, gasps, scoffs) by mixing ~20-25%
  native CustomVoice emotion anchor clips alongside your 100% dry studio mic clips.
- Uses a gentle learning rate (lr=2.5e-5, 8 epochs) so the talker never overfits into robotic flat cadence or loses
  English homograph intelligence (e.g. "live" /laɪv/ vs /lɪv/).
"""
import argparse, json, math, random, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import get_scheduler
from peft import LoraConfig, inject_adapter_in_model, get_peft_model_state_dict
from qwen_tts import Qwen3TTSModel

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="Path to Qwen3-TTS-12Hz-1.7B-CustomVoice")
ap.add_argument("--train_jsonl", required=True, help="Encoded JSONL from training/make_anchors.py")
ap.add_argument("--spk_init", required=True, help="Studio ECAPA centroid safetensors (norm15 key)")
ap.add_argument("--speaker", default="myvoice", help="Target speaker name in train_jsonl")
ap.add_argument("--out", default="runs/cv_lora_v1")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--lr", type=float, default=2.5e-5)
ap.add_argument("--spk_lr", type=float, default=4e-4)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--anchor_repeat", type=int, default=2)
ap.add_argument("--save_every", type=int, default=2)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

random.seed(a.seed)
torch.manual_seed(a.seed)
dev = torch.device(a.device)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

raw_rows = [json.loads(l) for l in open(a.train_jsonl, encoding="utf-8") if l.strip()]
target_rows = [r for r in raw_rows if r["speaker"] == a.speaker]
anchor_rows = [r for r in raw_rows if r["speaker"] != a.speaker]
print(f"Dataset: {len(target_rows)} studio '{a.speaker}' clips + {len(anchor_rows)}x{a.anchor_repeat} emotion anchors", flush=True)

# Load CustomVoice model (drop speech_tokenizer during training to save ~0.8 GB VRAM)
tts = Qwen3TTSModel.from_pretrained(a.base, dtype=torch.float16, attn_implementation="sdpa")
processor = tts.processor
model = tts.model
model.speech_tokenizer = None
model.to(dev)
cfg = model.config
tcfg = cfg.talker_config

for p in model.parameters():
    p.requires_grad_(False)

if hasattr(model.talker.model, "gradient_checkpointing_enable"):
    model.talker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
if hasattr(model.talker.code_predictor.model, "gradient_checkpointing_enable"):
    model.talker.code_predictor.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

lcfg = LoraConfig(
    r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05,
    target_modules=r".*talker.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
)
model = inject_adapter_in_model(lcfg, model)
lora_params = []
for n, p in model.named_parameters():
    if "lora_" in n:
        p.requires_grad_(True)
        p.data = p.data.float()
        lora_params.append(p)

spk_sd = load_file(a.spk_init)
spk_key = "norm15" if "norm15" in spk_sd else next(iter(spk_sd))
spk_init = spk_sd[spk_key].float().squeeze().to(dev)
target_spk = nn.Parameter(spk_init.clone().detach())  # [2048] fp32

ntr = sum(p.numel() for p in lora_params) + target_spk.numel()
print(f"Trainable: {ntr/1e6:.2f}M ({len(lora_params)} LoRA tensors + 2048-d speaker), alloc={torch.cuda.memory_allocated()/2**30:.2f}GB", flush=True)

def tok(s):
    return processor(text=s, return_tensors="pt")["input_ids"]

lang_id_en = tcfg.codec_language_id["english"]
special_text = torch.tensor([[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]], device=dev, dtype=torch.long)
codec_think_seq = torch.tensor([[tcfg.codec_think_id, tcfg.codec_think_bos_id, lang_id_en, tcfg.codec_think_eos_id]], device=dev, dtype=torch.long)
codec_pad_t = torch.tensor([[tcfg.codec_pad_id]], device=dev, dtype=torch.long)
codec_bos_t = torch.tensor([[tcfg.codec_bos_id]], device=dev, dtype=torch.long)


def build_prefill(text, instruct, speaker_name):
    """Exact bit-identical prefill matching modeling_qwen3_tts.py (non_streaming_mode=True)."""
    parts = []
    if instruct:
        inst_ids = tok(f"<|im_start|>user\n{instruct}<|im_end|>\n").to(dev)
        parts.append(model.talker.text_projection(model.talker.get_text_embeddings()(inst_ids)))

    input_id = tok(f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n").to(dev)
    role_emb = model.talker.text_projection(model.talker.get_text_embeddings()(input_id[:, :3]))

    tts_bos, tts_eos, tts_pad = model.talker.text_projection(
        model.talker.get_text_embeddings()(special_text)
    ).chunk(3, dim=1)

    c0 = model.talker.get_input_embeddings()(codec_think_seq)
    if speaker_name == a.speaker:
        spk_e = target_spk.to(c0.dtype).view(1, 1, -1)
    else:
        sid = tcfg.spk_id[speaker_name.lower()]
        spk_e = model.talker.get_input_embeddings()(torch.tensor([[sid]], device=dev, dtype=torch.long))
    c_pad = model.talker.get_input_embeddings()(codec_pad_t)
    c_bos = model.talker.get_input_embeddings()(codec_bos_t)

    c_block = torch.cat([c0, spk_e, c_pad], dim=1)
    t_block = torch.cat([tts_pad.expand(-1, 5, -1), tts_bos], dim=1)
    tag_emb = t_block + c_block

    text_body = input_id[:, 3:-5]
    txt_proj = torch.cat([
        model.talker.text_projection(model.talker.get_text_embeddings()(text_body)),
        tts_eos,
    ], dim=1)
    txt_emb = txt_proj + c_pad.expand(-1, txt_proj.shape[1], -1)
    bos_emb = tts_pad + c_bos

    prefill = torch.cat(parts + [role_emb, tag_emb, txt_emb, bos_emb], dim=1)
    return prefill, tts_pad


epoch_items_count = len(target_rows) + len(anchor_rows) * a.anchor_repeat
opt_steps_per_epoch = math.ceil(epoch_items_count / a.accum)
total_steps = opt_steps_per_epoch * a.epochs
opt = torch.optim.AdamW([
    {"params": lora_params, "lr": a.lr, "weight_decay": 0.01},
    {"params": [target_spk], "lr": a.spk_lr, "weight_decay": 0.0},
])
sched = get_scheduler("cosine", opt, num_warmup_steps=max(5, int(total_steps * 0.10)), num_training_steps=total_steps)


def save_ckpt(tag):
    sd = {k: v.detach().half().cpu() for k, v in get_peft_model_state_dict(model).items()}
    clean_sd = {(k[len("base_model.model."):] if k.startswith("base_model.model.") else k): v for k, v in sd.items()}
    f_lora = out / f"lora_{tag}.safetensors"
    f_spk = out / f"spk_{tag}.safetensors"
    save_file(clean_sd, str(f_lora))
    save_file({"spk": target_spk.detach().float().cpu().unsqueeze(0)}, str(f_spk))
    meta = {
        "rank": a.rank, "alpha": a.alpha, "base": "Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "speaker": a.speaker, "tag": tag, "spk_norm": round(target_spk.detach().float().norm().item(), 4),
    }
    (out / f"lora_{tag}.json").write_text(json.dumps(meta, indent=2))
    print(f"  [saved] {f_lora.name} ({f_lora.stat().st_size/2**20:.1f} MB) + {f_spk.name} (spk_norm={meta['spk_norm']})", flush=True)


t0 = time.time()
opt.zero_grad(set_to_none=True)
global_micro = 0
for ep in range(1, a.epochs + 1):
    items = list(target_rows) + list(anchor_rows) * a.anchor_repeat
    random.shuffle(items)
    f_tl_sum = f_sub_sum = f_n = 0.0
    a_tl_sum = a_sub_sum = a_n = 0.0

    for step, r in enumerate(items):
        codes_np = r["audio_codes"]
        T = len(codes_np)
        if T < 6 or T > 180:
            continue
        cids = torch.tensor(codes_np, device=dev, dtype=torch.long)
        inst = "" if (r["speaker"] == a.speaker and random.random() < 0.10) else r.get("instruct", "")

        with torch.amp.autocast("cuda", dtype=torch.float16):
            prefill, tts_pad = build_prefill(r["text"], inst, r["speaker"])
            P = prefill.shape[1]
            aud_emb = tts_pad.expand(-1, T, -1) + model.talker.get_input_embeddings()(cids[:, 0]).unsqueeze(0)
            cp_embs = model.talker.code_predictor.get_input_embeddings()
            for q in range(1, 16):
                aud_emb = aud_emb + cp_embs[q - 1](cids[:, q]).unsqueeze(0)

            x_in = torch.cat([prefill, aud_emb], dim=1)
            attn = torch.ones((1, P + T), device=dev, dtype=torch.long)
            o = model.talker(inputs_embeds=x_in, attention_mask=attn, output_hidden_states=True)

            logits_aud = o.logits[0, P - 1 : P + T, :].float()
            lab0 = torch.cat([cids[:, 0], torch.tensor([tcfg.codec_eos_token_id], device=dev, dtype=torch.long)], dim=0)
            tl = F.cross_entropy(logits_aud, lab0)

            # Chunked sub-talker (24 frames at a time = mathematically identical, fits 6 GB VRAM)
            hs = o.hidden_states[0][-1][0, P - 1 : P + T - 1, :]
            sub_losses = []
            for s0 in range(0, T, 24):
                s1 = min(T, s0 + 24)
                sl_c, _ = model.talker.forward_sub_talker_finetune(cids[s0:s1], hs[s0:s1])
                sub_losses.append(F.cross_entropy(sl_c.float().reshape(-1, sl_c.shape[-1]), cids[s0:s1, 1:].reshape(-1), reduction="sum"))
            sub = sum(sub_losses) / (T * 15)
            loss = tl + 0.5 * sub

        (loss / a.accum).backward()
        global_micro += 1

        if (step + 1) % a.accum == 0 or (step + 1) == len(items):
            torch.nn.utils.clip_grad_norm_(lora_params + [target_spk], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        if r["speaker"] == a.speaker:
            f_tl_sum += tl.item(); f_sub_sum += sub.item(); f_n += 1
        else:
            a_tl_sum += tl.item(); a_sub_sum += sub.item(); a_n += 1

        if global_micro % 50 == 0 or global_micro <= 3:
            mem = torch.cuda.max_memory_allocated() / 2**30
            print(f"  ep {ep} step {step+1}/{len(items)} [{r['speaker']:7s}] tl={tl.item():.3f} sub={sub.item():.3f} "
                  f"lr={sched.get_last_lr()[0]:.2e} spk_norm={target_spk.detach().float().norm().item():.2f} "
                  f"{time.time()-t0:.0f}s peak={mem:.2f}GB", flush=True)

    print(f"== EPOCH {ep}/{a.epochs} | {a.speaker}(tl={f_tl_sum/max(f_n,1):.3f}, sub={f_sub_sum/max(f_n,1):.3f}) "
          f"| anchor(tl={a_tl_sum/max(a_n,1):.3f}, sub={a_sub_sum/max(a_n,1):.3f}) | {time.time()-t0:.0f}s", flush=True)
    if ep % a.save_every == 0 or ep == a.epochs:
        save_ckpt(f"ep{ep}")

print("CUSTOMVOICE LORA TRAINING DONE!", flush=True)
