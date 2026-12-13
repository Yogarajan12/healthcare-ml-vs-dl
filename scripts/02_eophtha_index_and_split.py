"""Index the e-ophtha images without annotation masks and make patient-level splits.

Usage:
    python scripts/02_eophtha_index_and_split.py --root extracted_data
    python scripts/02_eophtha_index_and_split.py --root data_toy/eophtha

Writes results/eophtha_{train,val,test}.csv, which any image model can consume.
Training the CNN itself still lives in notebooks/02; point its loaders at these CSVs.
"""
import argparse
from pathlib import Path

from healthai import imaging


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="extracted_data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    index, n_ann = imaging.index_eophtha(args.root)
    print(f"Indexed {len(index)} fundus images; excluded {n_ann} annotation-mask files.")
    print(index.groupby(["lesion_type", "label"]).size().rename("images").to_string())

    train, val, test = imaging.train_val_test_split(index, seed=args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(out / f"eophtha_{name}.csv", index=False)
        print(f"{name:<5} {len(part):4d} images, {part['group'].nunique():3d} exams, "
              f"lesion share {part['label'].mean():.2f}")


if __name__ == "__main__":
    main()
