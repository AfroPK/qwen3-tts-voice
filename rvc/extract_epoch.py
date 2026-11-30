"""Export a small, usable voice model from Applio's latest training checkpoint (G_2333333.pth).

    cd $APPLIO && .venv/bin/python /path/to/extract_epoch.py <model-name>
    -> logs/<model-name>/<model-name>_<epoch>e_manual.pth

Why: Applio's `--save-every-weights` is a click flag with default True, so PASSING it turns the per-epoch small
models OFF. Run train_rvc.sh's watcher (or this by hand) to get one model per save and compare epochs by ear.
"""
import json
import os
import sys

sys.path.append(os.getcwd())
import torch  # noqa: E402
from rvc.train.process.extract_model import extract_model  # noqa: E402
from rvc.train.utils import HParams, replace_keys_in_dict  # noqa: E402

name = sys.argv[1]
d = f"logs/{name}"
c = torch.load(f"{d}/G_2333333.pth", map_location="cpu", weights_only=True)
ckpt = replace_keys_in_dict(replace_keys_in_dict(c["model"], ".weight_v", ".parametrizations.weight.original1"),
                            ".weight_g", ".parametrizations.weight.original0")
hps = HParams(**json.load(open(f"{d}/config.json")))
ep = c.get("iteration") or c.get("epoch")
out = f"{d}/{name}_{ep}e_manual.pth"
extract_model(ckpt=ckpt, sr=hps.data.sample_rate, name=name, model_path=out, epoch=ep, step=0, hps=hps,
              vocoder="HiFi-GAN")
print("EXTRACTED", out)
