"""Figures and numbers for the README: strategy comparison, confusion matrix,
Grad-CAM examples and a confidence-threshold triage analysis."""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn.functional as F
sys.path.insert(0, "src")
from model import Net  # noqa: E402

BEST = sys.argv[1] if len(sys.argv) > 1 else "balanced"
STRATS = ["baseline", "weighted", "balanced"]
d = np.load("data/wm811k_64.npz")
X, classes = d["X"], list(d["classes"])
K = len(classes)
M = {s: json.load(open(f"results/metrics_{s}.json")) for s in STRATS}
out = {}

# 1. Strategy comparison (per-class recall)
fig, ax = plt.subplots(figsize=(9, 3.6))
w = 0.27
for i, s in enumerate(STRATS):
    rec = [M[s]["report"][c]["recall"] for c in classes]
    ax.bar(np.arange(K) + (i - 1) * w, rec, w, label=f"{s} (macro-F1 {M[s]['test_macro_f1']:.3f})")
ax.set_xticks(range(K)); ax.set_xticklabels(classes, rotation=30)
ax.set_ylabel("test recall"); ax.set_ylim(0, 1); ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/recall_by_strategy.png", dpi=150)
out["strategies"] = {s: {"macro_f1": M[s]["test_macro_f1"], "accuracy": M[s]["test_accuracy"],
                         "recall": {c: M[s]["report"][c]["recall"] for c in classes}} for s in STRATS}

# 2. Confusion matrix of the best model (row-normalised)
cm = np.array(M[BEST]["confusion"], float)
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.2, 5.4))
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(K):
    for j in range(K):
        if cmn[i, j] >= 0.01:
            ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
ax.set_xticks(range(K)); ax.set_xticklabels(classes, rotation=45, ha="right")
ax.set_yticks(range(K)); ax.set_yticklabels(classes)
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{BEST}: row-normalised confusion")
fig.tight_layout(); fig.savefig("figures/confusion.png", dpi=150)

# 3. Grad-CAM on the last conv block
model = Net(K); model.load_state_dict(torch.load(f"results/model_{BEST}.pt", map_location="cpu")); model.eval()
acts = {}
layer = model.features[-1]
layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
layer.register_full_backward_hook(lambda m, gi, go: acts.__setitem__("g", go[0]))


def onehot(m):
    m = torch.from_numpy(m).long()
    return torch.stack([(m == 1), (m == 2)], 0).float()[None]


def gradcam(m, cls):
    x = onehot(m)
    logits = model(x); model.zero_grad(); logits[0, cls].backward()
    wts = acts["g"].mean((2, 3), keepdim=True)
    cam = F.relu((wts * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=m.shape, mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam * (m > 0)  # only inside the wafer


P = np.load(f"results/test_prob_{BEST}.npz")
prob, yt, idx = P["prob"], P["y"], P["idx"]
pred = prob.argmax(1)
show = [c for c in range(K) if classes[c] != "none"]
fig, axes = plt.subplots(2, len(show), figsize=(2 * len(show), 4.3))
cmap = matplotlib.colors.ListedColormap(["white", "#d9d9d9", "#222222"])
rng = np.random.default_rng(0)
for j, c in enumerate(show):
    ok = np.where((yt == c) & (pred == c))[0]
    i = rng.choice(ok)
    m = X[idx[i]]
    axes[0, j].imshow(m, cmap=cmap, vmin=0, vmax=2)
    axes[0, j].set_title(f"{classes[c]}\np={prob[i, c]:.2f}", fontsize=8)
    axes[1, j].imshow(m, cmap=cmap, vmin=0, vmax=2)
    axes[1, j].imshow(gradcam(m, c), cmap="jet", alpha=0.45 * (m > 0))
for a in axes.ravel():
    a.axis("off")
axes[0, 0].text(-8, 32, "wafer", rotation=90, va="center", fontsize=8)
axes[1, 0].text(-8, 32, "Grad-CAM", rotation=90, va="center", fontsize=8)
fig.tight_layout(); fig.savefig("figures/gradcam.png", dpi=150)

# 4. Triage: auto-accept predictions above a confidence threshold, send the rest to engineers
none_id = classes.index("none")
rows = []
for t in [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
    auto = prob.max(1) >= t
    rows.append({"threshold": t, "auto_share": float(auto.mean()),
                 "auto_accuracy": float((pred[auto] == yt[auto]).mean()) if auto.any() else None,
                 # defect wafers that the model auto-labelled as 'none' = missed defects
                 "missed_defects_share": float(((yt != none_id) & auto & (pred == none_id)).sum() / (yt != none_id).sum())})
out["triage"] = rows
defect = yt != none_id
out["defect_detection"] = {
    "defect_recall": float((pred[defect] != none_id).mean()),
    "false_alarm_rate": float((pred[~defect] != none_id).mean()),
    "defect_pattern_accuracy_on_defects": float((pred[defect] == yt[defect]).mean()),
}
json.dump(out, open("results/summary.json", "w"), indent=2)
print(json.dumps(out, indent=2))
