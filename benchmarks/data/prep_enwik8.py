"""Download enwik8 (first 100M bytes of English Wikipedia, a common byte-level
LM benchmark) and encode it byte-level for the GPT char-LM:
  enwik8           : raw bytes
  enwik8_train.bin : raw little-endian int64 token stream (byte ids)
  enwik8_meta.txt  : "vocab_size n_tokens"
  enwik8_meta.json : vocab_size, n_tokens, byte list
Run on a node with internet access (a login node). Falls back to a Gutenberg
corpus if the enwik8 mirror is unreachable.
"""
import json
import os
import sys
import urllib.request
import zipfile

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
raw = os.path.join(OUT, "enwik8")
ZURL = "http://mattmahoney.net/dc/enwik8.zip"


def fetch_enwik8():
    if os.path.exists(raw):
        return True
    try:
        zp = os.path.join(OUT, "enwik8.zip")
        print("downloading enwik8.zip (~36MB) ...")
        urllib.request.urlretrieve(ZURL, zp)
        with zipfile.ZipFile(zp) as z:
            z.extract("enwik8", OUT)
        os.remove(zp)
        return True
    except Exception as e:
        print(f"enwik8 download failed: {e}", file=sys.stderr)
        return False


if not fetch_enwik8():
    print("Falling back: concatenating Project Gutenberg texts.")
    urls = [
        "https://www.gutenberg.org/files/100/100-0.txt",   # complete Shakespeare
        "https://www.gutenberg.org/files/2600/2600-0.txt", # War and Peace
        "https://www.gutenberg.org/files/1342/1342-0.txt", # Pride and Prejudice
    ]
    buf = b""
    for u in urls:
        try:
            buf += urllib.request.urlopen(u, timeout=60).read()
        except Exception as e:
            print(f"  skip {u}: {e}", file=sys.stderr)
    open(raw, "wb").write(buf)

data_bytes = open(raw, "rb").read()
# byte-level: map each distinct byte value to a contiguous id
uniq = sorted(set(data_bytes))
vocab_size = len(uniq)
stoi = {b: i for i, b in enumerate(uniq)}
ids = np.fromiter((stoi[b] for b in data_bytes), dtype="<i8", count=len(data_bytes))
ids.tofile(os.path.join(OUT, "enwik8_train.bin"))
with open(os.path.join(OUT, "enwik8_meta.txt"), "w") as f:
    f.write(f"{vocab_size} {len(ids)}\n")
json.dump({"vocab_size": vocab_size, "n_tokens": int(len(ids)), "bytes": uniq},
          open(os.path.join(OUT, "enwik8_meta.json"), "w"))
print(f"enwik8: {len(ids)} tokens, vocab {vocab_size} -> {OUT}/enwik8_train.bin")
