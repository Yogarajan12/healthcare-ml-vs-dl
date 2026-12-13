"""Leak-free rerun of the text baseline: TF-IDF + SMOTE + LR on UCI Drug Reviews.

Trains on drugLibTrain_raw.tsv and evaluates once on the official drugLibTest_raw.tsv.
The decision threshold is chosen on out-of-fold training predictions, not on test data.

Usage:
    python scripts/03_drug_reviews_lr.py --train drugLibTrain_raw.tsv --test drugLibTest_raw.tsv
    python scripts/03_drug_reviews_lr.py --train data_toy/drug_train_toy.tsv \
        --test data_toy/drug_test_toy.tsv --n-boot 200

Writes results/drug_reviews_lr.json.
"""
import argparse
import json
from pathlib import Path

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from healthai import metrics, text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", default="drugLibTrain_raw.tsv")
    ap.add_argument("--test", default="drugLibTest_raw.tsv")
    ap.add_argument("--augment", type=int, default=0, help="perturbed copies per minority training review")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="results/drug_reviews_lr.json")
    args = ap.parse_args()

    X_train, y_train = text.load_druglib(args.train)
    X_test, y_test = text.load_druglib(args.test)
    if args.augment:
        X_train, y_train = text.augment_minority(X_train, y_train, args.augment, args.seed)

    model = text.make_lr(args.seed)
    model.fit(X_train, y_train)

    # Threshold from out-of-fold predictions on the training data only.
    cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    oof = cross_val_predict(clone(model.best_estimator_), X_train, y_train, cv=cv,
                            method="predict_proba")[:, 1]
    threshold = metrics.f1_optimal_threshold(y_train, oof)

    prob = model.predict_proba(X_test)[:, 1]
    results = {
        "n_train": len(y_train),
        "n_test": len(y_test),
        "best_params": model.best_params_,
        "cv_roc_auc": float(model.best_score_),
        "at_0.5": metrics.report(y_test, prob, 0.5, args.n_boot, args.seed),
        "at_val_threshold": metrics.report(y_test, prob, threshold, args.n_boot, args.seed),
        "top_coefficients": text.top_coefficients(model),
    }
    print(metrics.format_report("TF-IDF + LR @0.5", results["at_0.5"]))
    print(metrics.format_report("TF-IDF + LR @validation threshold", results["at_val_threshold"]))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
