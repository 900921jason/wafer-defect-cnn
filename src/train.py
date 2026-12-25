"""Train a small CNN on WM-811K wafer maps and evaluate on the official test split.

Imbalance strategies (pick with --strategy):
  baseline  plain cross-entropy, no augmentation
  weighted  class-weighted cross-entropy (weights ~ 1/sqrt(class frequency))
            + rotation/flip augmentation
  balanced  class-balanced sampling + rotation/flip augmentation
            (rare classes are drawn more often; each draw gets a random
            rotation/flip, so repeats are not identical)
"""
import argparse, json, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Net  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--strategy", choices=["baseline", "weighted", "balanced"], default="balanced")
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

d = np.load("data/wm811k_64.npz")
X, y, is_train, classes = d["X"], d["y"], d["train"], list(d["classes"])
K = len(classes)
tr_idx = np.where(is_train)[0]
te_idx = np.where(~is_train)[0]
tr_idx, va_idx = train_test_split(tr_idx, test_size=0.1, stratify=y[tr_idx], random_state=0)


def to_tensor(idx):
    m = torch.from_numpy(X[idx]).long()
    # two channels: good die, failing die (wafer background = both zero)
    return torch.stack([(m == 1), (m == 2)], 1).float(), torch.from_numpy(y[idx])


def augment(x):
    k = np.random.randint(4)
    x = torch.rot90(x, k, (2, 3))
    if np.random.rand() < 0.5:
        x = torch.flip(x, (3,))
    return x


model = Net(K).to(dev)
counts = np.bincount(y[tr_idx], minlength=K)
weight = None
if args.strategy == "weighted":
    w = 1 / np.sqrt(counts); w = w / w.mean()
    weight = torch.tensor(w, dtype=torch.float32, device=dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
steps_per_epoch = int(np.ceil(len(tr_idx) / args.batch))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_epoch)


@torch.no_grad()
def predict(idx, bs=1024):
    model.eval(); out = []
    for i in range(0, len(idx), bs):
        xb, _ = to_tensor(idx[i:i + bs])
        out.append(F.softmax(model(xb.to(dev)), 1).cpu())
    return torch.cat(out).numpy()


history = []
for ep in range(args.epochs):
    model.train(); t0 = time.time()
    if args.strategy == "balanced":
        pw = (1 / counts)[y[tr_idx]]
        order = np.random.choice(tr_idx, len(tr_idx), p=pw / pw.sum())
    else:
        order = np.random.permutation(tr_idx)
    tot = 0.0
    for i in range(0, len(order), args.batch):
        xb, yb = to_tensor(order[i:i + args.batch])
        if args.strategy != "baseline":
            xb = augment(xb)
        loss = F.cross_entropy(model(xb.to(dev)), yb.to(dev), weight=weight)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tot += loss.item() * len(yb)
    va_f1 = f1_score(y[va_idx], predict(va_idx).argmax(1), average="macro")
    history.append({"epoch": ep + 1, "loss": tot / len(order), "val_macro_f1": va_f1})
    print(f"ep {ep+1:2d} loss {tot/len(order):.4f} val macro-F1 {va_f1:.4f} ({time.time()-t0:.0f}s)", flush=True)

prob = predict(te_idx)
pred = prob.argmax(1)
yt = y[te_idx]
rep = classification_report(yt, pred, target_names=classes, digits=4, output_dict=True)
print(classification_report(yt, pred, target_names=classes, digits=4))
tag = args.strategy
torch.save(model.state_dict(), f"results/model_{tag}.pt")
np.savez_compressed(f"results/test_prob_{tag}.npz", prob=prob, y=yt, idx=te_idx)
json.dump({"args": vars(args), "classes": classes, "history": history,
           "test_macro_f1": f1_score(yt, pred, average="macro"),
           "test_accuracy": float((pred == yt).mean()),
           "report": rep, "confusion": confusion_matrix(yt, pred).tolist()},
          open(f"results/metrics_{tag}.json", "w"), indent=2)
