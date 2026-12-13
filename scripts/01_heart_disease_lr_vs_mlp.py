"""Leak-free rerun of the tabular track: Logistic Regression vs. MLP on UCI Cleveland.

Usage:
    python scripts/01_heart_disease_lr_vs_mlp.py                       # downloads from UCI
    python scripts/01_heart_disease_lr_vs_mlp.py --data data_toy/heart_toy.data --n-boot 200

Writes results/heart_disease.json with point estimates and 95% bootstrap CIs.
"""
import argparse
import json
from pathlib import Path

from healthai import metrics, tabular


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=tabular.UCI_URL, help="path or URL to processed.cleveland.data")
    ap.add_argument("--features", choices=["selected", "all"], default="selected")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="results/heart_disease.json")
    args = ap.parse_args()

    X, y = tabular.load_cleveland(args.data)
    if args.features == "selected":
        X = X[tabular.SELECTED_FEATURES]
    X_train, X_test, y_train, y_test = tabular.split(X, y, seed=args.seed)

    results = {"n_train": len(y_train), "n_test": len(y_test), "features": list(X.columns), "models": {}}
    for name, model in [("logistic_regression", tabular.make_lr(args.seed)),
                        ("mlp", tabular.make_mlp(args.seed))]:
        prob = tabular.fit_and_predict(model, X_train, y_train, X_test)
        rep = metrics.report(y_test, prob, n_boot=args.n_boot, seed=args.seed)
        rep["best_params"] = {k: str(v) for k, v in model.best_params_.items()}
        rep["cv_roc_auc"] = float(model.best_score_)
        results["models"][name] = rep
        print(metrics.format_report(name, rep))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
