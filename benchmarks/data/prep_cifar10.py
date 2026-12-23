"""Download CIFAR-10 (python pickle version) and write the normalized training
set read by both the ChAI and the PyTorch resumable vision trainers:
  cifar_train.bin  : raw little-endian float32, [50000,3,32,32] C-order, standardized
  cifar_labels.bin : raw little-endian int64, [50000]
  cifar_meta.txt   : "n_images n_classes" (= "50000 10")
Run on a node with internet access (a login node).
"""
import os
import pickle
import tarfile
import urllib.request

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
tgz = os.path.join(OUT, "cifar-10-python.tar.gz")
root = os.path.join(OUT, "cifar-10-batches-py")

if not os.path.isdir(root):
    if not os.path.exists(tgz):
        print("downloading CIFAR-10 (~170MB) ...")
        urllib.request.urlretrieve(URL, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(OUT)

imgs, labels = [], []
for i in range(1, 6):
    with open(os.path.join(root, f"data_batch_{i}"), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    imgs.append(d[b"data"])          # [10000, 3072] uint8
    labels.extend(d[b"labels"])
x = np.concatenate(imgs).reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
y = np.array(labels, dtype="<i8")

mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)
x = (x - mean) / std

np.ascontiguousarray(x, dtype="<f4").tofile(os.path.join(OUT, "cifar_train.bin"))
y.tofile(os.path.join(OUT, "cifar_labels.bin"))
open(os.path.join(OUT, "cifar_meta.txt"), "w").write(f"{len(y)} 10\n")
print(f"CIFAR-10: {len(y)} images [3,32,32], 10 classes -> {OUT}/cifar_train.bin")
