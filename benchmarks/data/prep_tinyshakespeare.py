"""Download TinyShakespeare, build a char vocab, encode to int64, and write:
  tinyshakespeare.txt : the raw text
  train.bin           : raw little-endian int64 token stream (C-order)
  meta.txt            : "vocab_size n_tokens" (one line, space-separated)
  meta.json           : full meta incl the char list (for decoding)
Run on a node with internet access (a login node). Compute nodes are usually offline.
"""
import json
import os
import urllib.request

import numpy as np

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = os.path.dirname(os.path.abspath(__file__))
txt_path = os.path.join(OUT, "tinyshakespeare.txt")

if not os.path.exists(txt_path):
    print("downloading tinyshakespeare ...")
    urllib.request.urlretrieve(URL, txt_path)

text = open(txt_path).read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = np.array([stoi[c] for c in text], dtype="<i8")
data.tofile(os.path.join(OUT, "train.bin"))

with open(os.path.join(OUT, "meta.txt"), "w") as f:
    f.write(f"{vocab_size} {len(data)}\n")
json.dump({"vocab_size": vocab_size, "n_tokens": int(len(data)), "chars": chars},
          open(os.path.join(OUT, "meta.json"), "w"))
print(f"tinyshakespeare: {len(data)} tokens, vocab {vocab_size} -> {OUT}/train.bin")
