"""Draw assets/overview.png: the study design at a glance (one row per modality)."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROWS = [
    ("Tabular", "UCI Cleveland\nHeart Disease\n303 patients",
     "Logistic Regression\n+ SMOTE", "MLP",
     "coefficients · SHAP\npermutation importance"),
    ("Imaging", "e-ophtha MA + EX\nfundus photographs",
     "SVM on raw pixels /\nHOG · LBP · GLCM", "CNN from scratch\nCNN features + SVM",
     "Grad-CAM · UMAP\npermutation importance"),
    ("Text", "UCI Drug Reviews\n(DrugLib.com)\n4,143 reviews",
     "TF-IDF + SMOTE\n+ Logistic Regression", "BERT-base architecture\n(random init)",
     "coefficients · token attributions\nattention · weight edits"),
]
COLS = {"data": 0.13, "stat": 0.38, "deep": 0.38, "interp": 0.64, "eval": 0.88}
STAT_C, DEEP_C, DATA_C, INT_C, EVAL_C = "#dbe9f6", "#fde3cf", "#eeeeee", "#e3f1e0", "#f3e6f5"


def box(ax, x, y, w, h, text, colour, weight="normal", size=8.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=colour, ec="#555555", lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, weight=weight, color="#222222")


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#777777", lw=0.9, shrinkA=0, shrinkB=0))


def main() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    for x, title in [(COLS["data"], "Dataset"), (COLS["stat"], "Statistical vs. deep model"),
                     (COLS["interp"], "Interpretability"), (COLS["eval"], "Compared on")]:
        ax.text(x, 0.965, title, ha="center", va="center", fontsize=10, weight="bold", color="#333333")

    ys = [0.77, 0.48, 0.19]
    for (modality, data, stat, deep, interp), y in zip(ROWS, ys):
        ax.text(0.012, y, modality, rotation=90, ha="center", va="center", fontsize=10, weight="bold", color="#333333")
        box(ax, COLS["data"], y, 0.17, 0.2, data, DATA_C)
        box(ax, COLS["stat"], y + 0.055, 0.2, 0.095, stat, STAT_C)
        box(ax, COLS["deep"], y - 0.055, 0.2, 0.095, deep, DEEP_C)
        box(ax, COLS["interp"], y, 0.22, 0.2, interp, INT_C, size=8)
        arrow(ax, COLS["data"] + 0.085, y + 0.03, COLS["stat"] - 0.1, y + 0.055)
        arrow(ax, COLS["data"] + 0.085, y - 0.03, COLS["deep"] - 0.1, y - 0.055)
        arrow(ax, COLS["stat"] + 0.1, y + 0.055, COLS["interp"] - 0.11, y + 0.03)
        arrow(ax, COLS["deep"] + 0.1, y - 0.055, COLS["interp"] - 0.11, y - 0.03)
        arrow(ax, COLS["interp"] + 0.11, y, COLS["eval"] - 0.085, 0.48 + (y - 0.48) * 0.35)

    box(ax, COLS["eval"], 0.48, 0.17, 0.5,
        "Accuracy\nROC / PR AUC\n\nInterpretability\n\nEfficiency\ninference time\nmemory · model size",
        EVAL_C, size=9)

    ax.text(COLS["stat"] - 0.1, 0.045, "■", color="#9cc3e6", fontsize=11, va="center")
    ax.text(COLS["stat"] - 0.08, 0.045, "statistical ML", fontsize=8.5, va="center", color="#333333")
    ax.text(COLS["stat"] + 0.03, 0.045, "■", color="#f6b98c", fontsize=11, va="center")
    ax.text(COLS["stat"] + 0.05, 0.045, "deep learning / hybrid", fontsize=8.5, va="center", color="#333333")

    out = Path(__file__).parent / "overview.png"
    fig.savefig(out, facecolor="white", bbox_inches="tight", dpi=200)
    from PIL import Image
    Image.open(out).convert("RGB").save(out)  # opaque, so it stays legible in dark mode
    print(out)


if __name__ == "__main__":
    main()
