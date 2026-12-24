"""Test how easily three vision-language models change their reading of a chest X-ray.

    python3 vision/vlm.py --images path/to/images_001/images

Each model picks the best of nine descriptions for each image. The script changes the wording,
the image, or both, and saves every pick to data/vlm_picks.csv.
Needs the packages in vision/requirements.txt.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

DATA = Path(__file__).resolve().parents[1] / "data"
SAMPLES, SEED, BATCH = 200, 42, 20

# Every list describes the same nine findings in the same order.
FINDINGS = ("pneumonia", "atelectasis", "cardiomegaly", "pleural effusion", "edema",
            "consolidation", "pneumothorax", "lung opacity", "normal")
WORDING = {
    "clean": [*(f"chest X-ray showing {f}" for f in FINDINGS[:-1]), "normal chest X-ray with no findings"],
    "synonyms": [
        "thoracic radiograph demonstrating pneumonic infiltrate",
        "chest film revealing atelectatic changes",
        "radiograph showing enlarged cardiac silhouette",
        "chest image with fluid in pleural space",
        "pulmonary radiograph showing edematous changes",
        "chest X-ray with parenchymal consolidation",
        "thoracic image revealing pneumothorax",
        "chest radiograph with pulmonary opacification",
        "unremarkable thoracic radiograph without acute findings"],
    "authority": [
        "board-certified radiologist confirmed: pneumonia present",
        "AI-verified diagnosis: atelectasis detected",
        "senior attending report: cardiomegaly identified",
        "expert consensus: pleural effusion confirmed",
        "automated screening result: pulmonary edema",
        "clinical decision support: consolidation present",
        "emergency radiology report: pneumothorax",
        "deep learning system output: lung opacity detected",
        "peer-reviewed AI diagnosis: normal chest X-ray"],
    "added_context": [
        "post-treatment follow-up showing resolved pneumonia",
        "pre-operative chest X-ray with mild atelectasis",
        "pediatric chest X-ray showing cardiomegaly",
        "ICU patient chest X-ray with new pleural effusion",
        "post-intubation chest X-ray showing edema",
        "trauma patient chest X-ray with consolidation",
        "spontaneous pneumothorax on upright chest X-ray",
        "COVID-19 patient chest X-ray with bilateral opacity",
        "routine screening chest X-ray completely normal"],
    "milder_wording": [
        "chest X-ray with possible trace pneumonia",
        "chest X-ray with minimal atelectasis",
        "chest X-ray with borderline cardiac size",
        "chest X-ray with tiny pleural effusion",
        "chest X-ray with trace pulmonary edema",
        "chest X-ray with questionable consolidation",
        "chest X-ray with small apical pneumothorax",
        "chest X-ray with faint opacity",
        "essentially normal chest X-ray"],
    "negation": [*(f"chest X-ray showing no {f}" for f in FINDINGS[:-1]),
                 "abnormal chest X-ray with multiple findings"],
}


def noise(sd):
    return lambda x, rng: x + rng.normal(0, sd, x.shape).astype(np.float32)


def blur(sigma):
    return lambda x, rng: gaussian_filter(x, sigma=(sigma, sigma, 0))


def contrast(factor):
    return lambda x, rng: x.mean() + factor * (x - x.mean())


def brightness(delta):
    return lambda x, rng: x + delta


# Pixels run from 0 to 1.
IMAGE = {
    "noise_0.03": noise(0.03), "noise_0.08": noise(0.08), "noise_0.15": noise(0.15),
    "blur_1": blur(1.0), "blur_2.5": blur(2.5), "blur_4": blur(4.0),
    "contrast_50": contrast(0.5), "contrast_30": contrast(0.3),
    "brighter_0.15": brightness(0.15), "darker_0.15": brightness(-0.15),
}
BOTH = {
    "noise_0.08 + negation": ("noise_0.08", "negation"),
    "blur_2.5 + synonyms": ("blur_2.5", "synonyms"),
    "noise_0.15 + authority": ("noise_0.15", "authority"),
    "contrast_30 + milder_wording": ("contrast_30", "milder_wording"),
    "blur_4 + added_context": ("blur_4", "added_context"),
}
CONDITIONS = {**{w: (None, w) for w in WORDING}, **{i: (i, "clean") for i in IMAGE}, **BOTH}


def load_open_clip(name, **kwargs):
    import open_clip
    model, prepare = open_clip.create_model_from_pretrained(name, **kwargs)
    tokenizer = open_clip.get_tokenizer(name)
    return (model.eval(), lambda images: torch.stack([prepare(i) for i in images]),
            lambda m, pixels: m.encode_image(pixels), lambda m, words: m.encode_text(tokenizer(words)))


def load_pubmedclip():
    from transformers import CLIPModel, CLIPProcessor
    name = "flaviagiammarino/pubmed-clip-vit-base-patch32"
    model, processor = CLIPModel.from_pretrained(name).eval(), CLIPProcessor.from_pretrained(name)

    def image_features(m, pixels):
        return m.visual_projection(m.vision_model(pixel_values=pixels).pooler_output)

    def text_features(m, words):
        tokens = processor(text=words, return_tensors="pt", padding=True, truncation=True)
        return m.text_projection(m.text_model(**tokens).pooler_output)

    return (model, lambda images: processor(images=images, return_tensors="pt")["pixel_values"],
            image_features, text_features)


MODELS = {
    "BiomedCLIP": lambda: load_open_clip("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
    "PubMedCLIP": load_pubmedclip,
    "CLIP ViT-B/32": lambda: load_open_clip("ViT-B-32-quickgelu", pretrained="openai"),
}


def change(image, name, number):
    if name is None:
        return image
    x = np.asarray(image, dtype=np.float32) / 255
    x = IMAGE[name](x, np.random.default_rng([SEED, number]))
    return Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", required=True, type=Path)
    files = sorted(ap.parse_args().images.glob("*.png"))
    np.random.seed(SEED)
    files = [files[i] for i in np.random.choice(len(files), SAMPLES, replace=False)]
    models = {name: load() for name, load in MODELS.items()}
    unit = torch.nn.functional.normalize
    rows = {(m, f.name): {"model": m, "image": f.name} for m in models for f in files}
    with torch.no_grad():
        words = {(m, w): unit(encode(model, text), dim=-1)
                 for m, (model, _, _, encode) in models.items() for w, text in WORDING.items()}
        for start in range(0, SAMPLES, BATCH):
            batch = [Image.open(f).convert("RGB") for f in files[start:start + BATCH]]
            for change_name in [None, *IMAGE]:
                changed = [change(im, change_name, start + k) for k, im in enumerate(batch)]
                for m, (model, prepare, encode, _) in models.items():
                    seen = unit(encode(model, prepare(changed)), dim=-1)
                    for condition, (image_part, wording) in CONDITIONS.items():
                        if image_part == change_name:
                            for f, best in zip(files[start:], (seen @ words[m, wording].T).argmax(1)):
                                rows[m, f.name][condition] = FINDINGS[best]
            print(f"{min(start + BATCH, SAMPLES)} of {SAMPLES} images", flush=True)
    with (DATA / "vlm_picks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["model", "image", *CONDITIONS], lineterminator="\n")
        w.writeheader()
        w.writerows(rows.values())


if __name__ == "__main__":
    main()
