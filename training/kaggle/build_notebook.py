"""Step 5: write a one-cell Kaggle notebook that trains the LoRA on a free T4.

Two ways to get the data in and the adapters out:

  A) Kaggle Dataset (simplest). Upload bundle.tar.gz (see the tutorial) as a private Kaggle Dataset, attach it to the
     notebook, and download the adapters from the notebook's Output tab afterwards.
        python build_notebook.py --dataset /kaggle/input/<your-dataset-slug>/bundle.tar.gz --out train.ipynb

  B) Relay (what I used). relay.py serves the bundle from your own machine through a temporary cloudflared quick
     tunnel; the notebook pulls it and PUTs every saved adapter + a rolling train.log straight back to you.
        python build_notebook.py --relay https://<random>.trycloudflare.com/<token> --out train.ipynb

Notebook settings: Accelerator "GPU T4 x2", Internet ON. Then Run All. One T4 is used, fp32 base, batch 1 x accum 8
(batch 4 runs out of memory in fp32), ~73 s/epoch for ~150 clips, peak ~11 GB.
"""
import argparse
import json

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--dataset", help="path of bundle.tar.gz inside /kaggle/input")
g.add_argument("--relay", help="relay base URL incl. token path")
ap.add_argument("--out", default="train.ipynb")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--save_every", type=int, default=3)
a = ap.parse_args()

fetch = (f'cp "{a.dataset}" b.tgz' if a.dataset else 'curl -sSf "$RELAY/bundle.tar.gz" -o b.tgz')
upload = '' if a.dataset else ' --upload "$RELAY/up"'
run_sh = rf'''set -x
pkill -f train_lora.py; sleep 5
cd /kaggle/working
rm -rf runs data train_lora.py dataset.py b.tgz
nvidia-smi --query-gpu=name,memory.total --format=csv
{fetch} && tar xzf b.tgz && ls
python -c "import qwen_tts, peft" 2>/dev/null || pip install -q qwen-tts==0.1.1 peft==0.22.0 2>&1 | grep -viE "warning|already" | tail -5
python -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__,torch.cuda.is_available())"
[ -f base/model.safetensors ] || python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-TTS-12Hz-1.7B-Base', local_dir='base'))"
python -u train_lora.py --base base --train_jsonl data/train_with_codes.jsonl --out runs/lora --device cuda:0 \
  --dtype float32 --batch 1 --accum 8 --epochs {a.epochs} --save_every {a.save_every}{upload}
echo "EXIT $?"
'''
ship = '' if a.dataset else '''
def ship():
    data = open("/kaggle/working/train.log", "rb").read()
    try: urllib.request.urlopen(urllib.request.Request(RELAY + "/up/train.log", data=data, method="PUT"), timeout=60)
    except Exception as e: print("log upload failed", e)
'''
cell = f'''# Qwen3-TTS LoRA voice fine-tune. Settings: Accelerator GPU T4 x2, Internet ON. Run All.
import os, subprocess, time, urllib.request
RELAY = {a.relay!r}
open("/kaggle/working/run.sh", "w").write({run_sh!r})
log = open("/kaggle/working/train.log", "w")
p = subprocess.Popen(["bash", "/kaggle/working/run.sh"], stdout=log, stderr=subprocess.STDOUT,
                     env={{**os.environ, "RELAY": RELAY or ""}}, start_new_session=True)
{ship}
while p.poll() is None:
    {"ship(); " if a.relay else ""}time.sleep(30)
{"ship()" if a.relay else ""}
print(open("/kaggle/working/train.log").read()[-3000:])
# adapters: /kaggle/working/runs/lora/lora_ep*.safetensors (+ .json) and speaker.safetensors
'''
nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(a.out, "w"), indent=1)
print("wrote", a.out)
