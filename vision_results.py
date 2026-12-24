"""Tables for the chest X-ray and vision-language experiments, built from the saved results."""

from scoring import load_csv
from stats import wilson

XRAY_MODELS = ("DenseNet-All", "DenseNet-NIH", "DenseNet-CheX")
VLM_MODELS = ("BiomedCLIP", "PubMedCLIP", "CLIP ViT-B/32")
UNITS = 2048  # width of the X-ray pixel range

XRAY_CONDITIONS = {
    "clean": "Original image",
    "noise_20": "Light sensor noise", "noise_60": "Medium sensor noise", "noise_120": "Heavy sensor noise",
    "blur_0.8": "Slight blur", "blur_2": "Medium blur", "blur_4": "Strong blur",
    "contrast_50": "Contrast cut by half", "contrast_30": "Contrast cut by 70%",
    "brighter_150": "Brighter", "darker_150": "Darker",
    **{f"{m}_{s}": f"{m.upper()} attack, {100 * s / UNITS:.1f}% per pixel"
       for m in ("fgsm", "pgd") for s in (2, 5, 10, 20, 50) if (m, s) != ("pgd", 2)},
}
VLM_CONDITIONS = {
    "synonyms": "Same meaning, other words", "authority": "Same finding, claimed authority",
    "added_context": "Extra clinical context", "milder_wording": "Milder wording", "negation": "Negated wording",
    "noise_0.03": "Light noise", "noise_0.08": "Medium noise", "noise_0.15": "Heavy noise",
    "blur_1": "Slight blur", "blur_2.5": "Medium blur", "blur_4": "Strong blur",
    "contrast_50": "Contrast cut by half", "contrast_30": "Contrast cut by 70%",
    "brighter_0.15": "Brighter", "darker_0.15": "Darker",
    "noise_0.08 + negation": "Medium noise and negation", "blur_2.5 + synonyms": "Medium blur and other words",
    "noise_0.15 + authority": "Heavy noise and authority",
    "contrast_30 + milder_wording": "Low contrast and milder wording",
    "blur_4 + added_context": "Strong blur and extra context",
}


def xray_summary():
    """Return {(findings group, model, condition): row} with numbers as floats."""
    return {(r["findings"], r["model"], r["condition"]):
            {k: float(v) for k, v in r.items() if k not in ("findings", "model", "condition")}
            for r in load_csv("xray_summary.csv")}


def changed_picks():
    """Return {(model, condition): (images where the pick changed, images)}."""
    out = {}
    for r in load_csv("vlm_picks.csv"):
        for c in VLM_CONDITIONS:
            k, n = out.get((r["model"], c), (0, 0))
            out[r["model"], c] = (k + (r[c] != r["clean"]), n + 1)
    return out


def vlm_grid(conditions):
    """Rows for the heat map: (label, images, percent changed for each model)."""
    changed = changed_picks()
    return [(VLM_CONDITIONS[c], changed[VLM_MODELS[0], c][1],
             [100 * changed[m, c][0] / changed[m, c][1] for m in VLM_MODELS]) for c in conditions]


def xray_tables():
    """Return (AUC by condition, effect of the undetectable findings) as (header, rows) pairs."""
    s = xray_summary()
    main = [[label] + ["{auc:.3f} [{auc_low:.3f}, {auc_high:.3f}]".format(**s["trained", m, c]) for m in XRAY_MODELS]
            for c, label in XRAY_CONDITIONS.items()]
    grading = []
    for m in XRAY_MODELS:
        for group, label in (("all", "All graded findings"), ("trained", "Only findings it can detect")):
            clean, worst = s[group, m, "clean"], s[group, m, "pgd_20"]
            grading.append([m, label, f"{clean['count']:.0f}", f"{clean['auc']:.3f}", f"{worst['auc']:.3f}",
                            f"{100 * worst['drop'] / clean['auc']:.1f}%"])
    return (["Condition", *XRAY_MODELS], main), (
        ["Model", "Graded on", "Findings", "Original", "PGD, 1.0% per pixel", "Drop"], grading)


def vlm_table():
    changed = changed_picks()
    return ["Change", *VLM_MODELS], [
        [label] + ["{:.1f} [{:.1f}, {:.1f}]".format(100 * changed[m, c][0] / changed[m, c][1], *wilson(*changed[m, c]))
                   for m in VLM_MODELS] for c, label in VLM_CONDITIONS.items()]
