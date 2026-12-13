"""Generate small synthetic datasets that match the real input schemas.

They exist so the pipelines and tests run end-to-end without the real data. The values
are random with a little planted signal; no result on them means anything clinically.

Usage: python data_toy/make_toy_data.py [--out data_toy]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def make_heart(out: Path, n: int = 160, seed: int = 0) -> Path:
    """UCI processed.cleveland.data format: 14 comma-separated columns, '?' for missing."""
    rng = np.random.default_rng(seed)
    ca = rng.integers(0, 4, n).astype(float)
    thal = rng.choice([3.0, 6.0, 7.0], n, p=[0.55, 0.1, 0.35])
    cp = rng.integers(1, 5, n).astype(float)
    thalach = rng.normal(150, 22, n).round()
    risk = 0.9 * ca + 0.6 * (thal == 7) + 0.5 * (cp == 4) - 0.03 * (thalach - 150)
    num = np.where(risk + rng.normal(0, 0.8, n) > 1.0, rng.integers(1, 5, n), 0)
    df = pd.DataFrame({
        "age": rng.integers(29, 78, n), "sex": rng.integers(0, 2, n), "cp": cp,
        "trestbps": rng.normal(131, 17, n).round(), "chol": rng.normal(246, 50, n).round(),
        "fbs": rng.integers(0, 2, n), "restecg": rng.integers(0, 3, n), "thalach": thalach,
        "exang": rng.integers(0, 2, n), "oldpeak": rng.gamma(1.2, 0.9, n).round(1),
        "slope": rng.integers(1, 4, n), "ca": ca, "thal": thal, "num": num,
    }).astype(object)
    df.loc[rng.choice(n, 4, replace=False), "ca"] = "?"
    df.loc[rng.choice(n, 2, replace=False), "thal"] = "?"
    path = out / "heart_toy.data"
    df.to_csv(path, header=False, index=False)
    return path


POS = ["worked great", "pain relief was excellent", "no side effects", "felt much better",
       "highly effective", "sleep improved", "cleared up my skin", "would recommend"]
NEG = ["did not work", "terrible nausea", "made the pain worse", "severe headaches",
       "stopped taking it", "awful dizziness", "no improvement at all", "would not recommend"]
NEUTRAL = ["took it daily", "dose was 20 mg", "prescribed for six weeks", "taken at night"]


def make_druglib(out: Path, n_train: int = 140, n_test: int = 60, seed: int = 0) -> tuple[Path, Path]:
    """DrugLib TSV format with the columns the pipelines read."""
    rng = np.random.default_rng(seed)

    def frame(n: int) -> pd.DataFrame:
        rating = rng.choice(np.arange(1, 11), n, p=[.06, .05, .05, .05, .07, .07, .1, .17, .18, .2])
        rows = []
        for i, r in enumerate(rating):
            pool = POS if r > 5 else NEG
            if rng.random() < 0.15:  # label noise so the task is not trivial
                pool = NEG if r > 5 else POS
            pick = lambda k: " ".join(rng.choice(pool + NEUTRAL, k))
            rows.append({
                "Unnamed: 0": i, "urlDrugName": f"drug{rng.integers(1, 30)}", "rating": int(r),
                "effectiveness": "Considerably Effective", "sideEffects": "Mild Side Effects",
                "condition": "toy condition", "benefitsReview": pick(3),
                "sideEffectsReview": pick(2), "commentsReview": pick(3),
            })
        return pd.DataFrame(rows)

    train, test = out / "drug_train_toy.tsv", out / "drug_test_toy.tsv"
    frame(n_train).to_csv(train, sep="\t", index=False)
    frame(n_test).to_csv(test, sep="\t", index=False)
    return train, test


def make_eophtha(out: Path, seed: int = 0) -> Path:
    """Folder tree mirroring e_optha_MA / e_optha_EX, including Annotation_* mask folders."""
    rng = np.random.default_rng(seed)
    root = out / "eophtha"

    def fundus(lesion: bool) -> Image.Image:
        img = np.zeros((64, 64, 3), np.uint8)
        yy, xx = np.mgrid[:64, :64]
        disc = (yy - 32) ** 2 + (xx - 32) ** 2 < 28 ** 2
        img[disc] = (rng.normal([150, 60, 30], 12, (disc.sum(), 3))).clip(0, 255)
        if lesion:
            for _ in range(rng.integers(2, 6)):
                y, x = rng.integers(16, 48, 2)
                img[y - 1:y + 2, x - 1:x + 2] = (40, 10, 10)
        return Image.fromarray(img)

    for db, lesion_dir, n_lesion, n_healthy in [("e_optha_MA", "MA", 8, 10), ("e_optha_EX", "EX", 5, 4)]:
        for k in range(n_lesion):
            exam = f"E{k:07d}"
            d = root / db / lesion_dir / exam
            d.mkdir(parents=True, exist_ok=True)
            n_img = 1 + int(rng.random() < 0.3)  # some exams have two images
            for j in range(n_img):
                fundus(True).save(d / f"img{j}.jpg")
                m = root / db / f"Annotation_{lesion_dir}" / exam
                m.mkdir(parents=True, exist_ok=True)
                mask = (rng.random((64, 64)) > 0.995).astype(np.uint8) * 255
                Image.fromarray(mask).save(m / f"img{j}.png")
        for k in range(n_healthy):
            d = root / db / "healthy" / f"C{k:07d}"
            d.mkdir(parents=True, exist_ok=True)
            fundus(False).save(d / "img0.jpg")
    return root


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(Path(__file__).parent))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    print(make_heart(out))
    print(*make_druglib(out))
    print(make_eophtha(out))


if __name__ == "__main__":
    main()
