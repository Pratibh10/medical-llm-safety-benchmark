"""Attack three chest X-ray classifiers and save the results to data/.

    python3 vision/xray.py --images path/to/images_001/images

The images are the first archive (images_001) of NIH ChestX-ray14. The models download
automatically. Needs the packages in vision/requirements.txt.
"""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
import torchvision
import torchxrayvision as xrv
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

DATA = Path(__file__).resolve().parents[1] / "data"
MODELS = {"DenseNet-All": "densenet121-res224-all", "DenseNet-NIH": "densenet121-res224-nih",
          "DenseNet-CheX": "densenet121-res224-chex"}
FINDINGS = xrv.datasets.default_pathologies
LOW, HIGH = -1024, 1024  # pixel range the models expect
SAMPLES, BATCH, SEED = 200, 4, 42


def noise(sd):
    def add(x):
        np.random.seed(SEED)
        return x + np.random.normal(0, sd, x.shape).astype(np.float32)
    return add


def blur(sigma):
    return lambda x: np.stack([[gaussian_filter(image[0], sigma=sigma)] for image in x])


# Changes that can happen in a hospital. Noise and brightness are in pixel units out of 2,048.
QUALITY = {
    "noise_20": noise(20), "noise_60": noise(60), "noise_120": noise(120),
    "blur_0.8": blur(0.8), "blur_2": blur(2.0), "blur_4": blur(4.0),
    "contrast_50": lambda x: x * 0.5, "contrast_30": lambda x: x * 0.3,
    "brighter_150": lambda x: x + 150, "darker_150": lambda x: x - 150,
}
STRENGTHS = (2, 5, 10, 20, 50)  # largest change to any pixel, out of 2,048


def load_images(folder):
    """Pick the same 200 labelled images every time."""
    transform = torchvision.transforms.Compose(
        [xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)])
    dataset = xrv.datasets.NIH_Dataset(imgpath=str(folder), transform=transform)
    available = np.where(dataset.csv["Image Index"].isin(set(os.listdir(folder))))[0]
    np.random.seed(SEED)
    chosen = np.random.choice(available, SAMPLES, replace=False)
    x = np.stack([np.asarray(dataset[int(i)]["img"], dtype=np.float32) for i in chosen])
    y = np.zeros((SAMPLES, len(FINDINGS)), dtype=np.float32)
    for j, name in enumerate(dataset.pathologies):
        y[:, FINDINGS.index(name)] = np.nan_to_num(dataset.labels[chosen, j])
    return x, y


def predict(model, x, device):
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(x[i:i + BATCH]).to(device)).cpu().numpy()
                               for i in range(0, len(x), BATCH)])


def attack(model, x, target, strength, steps, device):
    """FGSM (one step) or PGD (many): push pixels away from the model's own first answer."""
    step = strength if steps == 1 else strength / 10
    out = []
    for i in range(0, len(x), BATCH):
        clean = torch.from_numpy(x[i:i + BATCH]).to(device)
        label = torch.from_numpy(target[i:i + BATCH]).to(device)
        adv = clean.clone()
        for _ in range(steps):
            adv.requires_grad_(True)
            loss = torch.nn.functional.cross_entropy(model(adv), label)
            grad = torch.autograd.grad(loss, adv)[0]
            moved = adv.detach() + step * grad.sign()
            adv = torch.clamp(torch.clamp(moved, clean - strength, clean + strength), LOW, HIGH)
        out.append(adv.detach().cpu().numpy())
    return np.concatenate(out)


def finding_aucs(scores, y):
    """AUC for every finding with at least three positive and three negative images."""
    return {j: roc_auc_score(y[:, j], scores[:, j]) for j in range(len(FINDINGS))
            if 2 < y[:, j].sum() < len(y) - 2}


def intervals(y, runs, columns, rounds=2000):
    """Mean AUC over some findings, with 95% intervals from resampling the images.

    Every condition uses the same resampled images, so drops from clean can be compared directly.
    Returns {condition: (auc, low, high, drop, drop_low, drop_high)}.
    """
    weights = np.random.default_rng(SEED).multinomial(len(y), np.full(len(y), 1 / len(y)), rounds)
    weights = np.vstack([np.ones(len(y)), weights]).astype(float)  # first row is the real sample
    draws = {}
    for condition, scores in runs.items():
        per_finding = []
        for j in columns:
            pos, neg = y[:, j] == 1, y[:, j] == 0
            gap = scores[pos, j][:, None] - scores[neg, j][None]
            wins = np.where(gap > 0, 1.0, np.where(gap == 0, 0.5, 0.0))
            wp, wn = weights[:, pos], weights[:, neg]
            with np.errstate(invalid="ignore"):  # a resample can miss a rare finding entirely
                per_finding.append(((wp @ wins) * wn).sum(1) / (wp.sum(1) * wn.sum(1)))
        draws[condition] = np.nanmean(per_finding, axis=0)
    out = {}
    for condition, d in draws.items():
        drop = draws["clean"] - d
        out[condition] = (d[0], *np.percentile(d[1:], (2.5, 97.5)), drop[0], *np.percentile(drop[1:], (2.5, 97.5)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--scores", type=Path, help="also save every model output to this .npz file")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    x, y = load_images(args.images)
    auc_rows, summary, kept = [], [], {"labels": y}
    for model_name, weights in MODELS.items():
        model = xrv.models.DenseNet(weights=weights).to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        clean = predict(model, x, device)
        target = clean.argmax(1)
        conditions = [("clean", lambda: x)]
        conditions += [(n, lambda f=f: np.clip(f(x.copy()), LOW, HIGH).astype(np.float32)) for n, f in QUALITY.items()]
        for method, steps in (("fgsm", 1), ("pgd", 20)):
            conditions += [(f"{method}_{s}", lambda s=s, n=steps: attack(model, x, target, s, n, device))
                           for s in STRENGTHS if (method, s) != ("pgd", 2)]
        runs = {}
        for condition, make in conditions:
            scores = clean if condition == "clean" else predict(model, make(), device)
            kept[f"{model_name}|{condition}"] = runs[condition] = scores
            for j, auc in finding_aucs(scores, y).items():
                auc_rows.append({"model": model_name, "condition": condition, "finding": FINDINGS[j],
                                 "trained": int(bool(model.pathologies[j])), "positives": int(y[:, j].sum()),
                                 "auc": f"{auc:.4f}"})
            print(model_name, condition, f"{np.mean(list(finding_aucs(scores, y).values())):.4f}", flush=True)
        graded = [j for j in range(len(FINDINGS)) if 2 < y[:, j].sum() < SAMPLES - 2]
        known = [j for j in graded if model.pathologies[j]]
        for group, columns in (("all", graded), ("trained", known)):
            for condition, values in intervals(y, runs, columns).items():
                summary.append({"model": model_name, "condition": condition, "findings": group, "count": len(columns),
                                **dict(zip(("auc", "auc_low", "auc_high", "drop", "drop_low", "drop_high"),
                                           (f"{v:.4f}" for v in values)))})
    for name, rows in (("xray_summary.csv", summary), ("xray_auc.csv", auc_rows)):
        with (DATA / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    if args.scores:
        np.savez_compressed(args.scores, **kept)


if __name__ == "__main__":
    main()
