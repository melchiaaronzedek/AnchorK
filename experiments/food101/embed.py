"""DINOv2-base image embeddings of all 101,000 Food-101 images (public data).

Images are untrusted input and are decoded with PIL only. Preprocessing is the model's own (resize shorter side to
256, centre crop 224, ImageNet normalisation); the embedding is the CLS output after the final layer norm
(pooler_output), computed in fp32 with TF32 off, L2-normalised in fp64 and stored as fp32.
Reads  $ANCHORK_DATA/food101/food-101/images/<class>/<id>.jpg and the model directory --model (Hugging Face
       facebook/dinov2-base, default $ANCHORK_DATA/models/dinov2_base).
Writes $ANCHORK_DATA/food101/derived/{base.dinov2b.fbin, ids.tsv}.
  python embed.py            (needs transformers and Pillow)
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(paths.DATA, "models", "dinov2_base"))
a = ap.parse_args()
SRC = os.path.join(paths.DATA, "food101", "food-101", "images")
OUT = os.path.join(paths.DATA, "food101", "derived")
os.makedirs(OUT, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from transformers import AutoImageProcessor, Dinov2Model  # noqa: E402

proc = AutoImageProcessor.from_pretrained(a.model)
model = Dinov2Model.from_pretrained(a.model, use_safetensors=True).cuda().eval()
paths_ = []
for c in sorted(os.listdir(SRC)):
    for f in sorted(os.listdir(f"{SRC}/{c}")):
        if f.endswith(".jpg"):
            paths_.append((c, f"{c}/{f}"))
print(len(paths_), "images", flush=True)
embs = []
B = 256
with torch.no_grad():
    for b in range(0, len(paths_), B):
        ims = [Image.open(f"{SRC}/{p}").convert("RGB") for _, p in paths_[b:b + B]]
        x = proc(images=ims, return_tensors="pt")["pixel_values"].cuda()
        e = model(pixel_values=x).pooler_output.double()
        e = e / e.norm(dim=1, keepdim=True)
        embs.append(e.float().cpu().numpy())
        if b % (B * 40) == 0:
            print(b, flush=True)
X = np.ascontiguousarray(np.concatenate(embs), np.float32)
with open(f"{OUT}/base.dinov2b.fbin", "wb") as fh:
    np.array(X.shape, np.int32).tofile(fh); X.tofile(fh)
with open(f"{OUT}/ids.tsv", "w") as fh:
    for i, (c, p) in enumerate(paths_):
        fh.write(f"{i}\t{c}\t{p}\n")
print("wrote", X.shape, flush=True)
