"""Score predicted word embeddings against the actual HistWords embeddings.

Usage:
    python score.py --gold GOLD.npz --pred PRED.npz [--json]

Both files are NumPy .npz archives with one row per (word, target decade):
    words    (n,) str     the word
    years    (n,) int     the decade being predicted, e.g. 1970
    vectors  (n, d) float the embedding (gold: actual, pred: predicted)
The gold file also holds
    previous (n, d) float the actual embedding one decade before the target

Rows are matched on (word, year); every gold row needs exactly one prediction.

Metrics, computed over all rows and per target decade (see scoring.md):
    cos      mean cosine similarity between predicted and actual vectors
             (headline metric, higher is better)
    MSE      mean squared error per dimension (the training loss)
    Spearman rank correlation between predicted change 1 - cos(pred, previous)
             and actual change 1 - cos(actual, previous)
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def load_npz(path: Path, keys: list[str]) -> dict[str, np.ndarray]:
    """Load the named arrays from an .npz file, checking they are present."""
    with np.load(path, allow_pickle=False) as data:
        missing = set(keys) - set(data.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        return {k: data[k] for k in keys}


def row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between matching rows of a and b."""
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if np.any(norms == 0):
        raise ValueError("Cannot compute cosine similarity for a zero vector")
    return np.einsum("ij,ij->i", a, b) / norms


def align(gold: dict[str, np.ndarray], pred: dict[str, np.ndarray]) -> np.ndarray:
    """Return predicted vectors reordered to match the gold rows."""
    if pred["vectors"].shape[1] != gold["vectors"].shape[1]:
        raise ValueError(f"Dimension mismatch: pred {pred['vectors'].shape[1]}, "
                         f"gold {gold['vectors'].shape[1]}")
    if not np.isfinite(pred["vectors"]).all():
        raise ValueError("Predictions contain non-finite values")

    pred_index: dict[tuple[str, int], int] = {}
    for i, key in enumerate(zip(pred["words"].tolist(), pred["years"].tolist())):
        if key in pred_index:
            raise ValueError(f"Duplicate prediction for {key}")
        pred_index[key] = i

    rows = []
    missing = 0
    for key in zip(gold["words"].tolist(), gold["years"].tolist()):
        idx = pred_index.get(key)
        if idx is None:
            missing += 1
        else:
            rows.append(idx)
    if missing:
        raise ValueError(f"{missing} gold rows have no prediction")
    if len(pred_index) > len(rows):
        print(f"Warning: {len(pred_index) - len(rows)} predictions match no gold row and are ignored")
    return pred["vectors"][np.array(rows)].astype(np.float64)


def score(actual: np.ndarray, predicted: np.ndarray, previous: np.ndarray) -> dict:
    """All metrics for aligned (n, d) arrays."""
    cos = row_cosine(predicted, actual)
    pred_change = 1.0 - row_cosine(predicted, previous)
    gold_change = 1.0 - row_cosine(actual, previous)
    # Rank correlation is undefined when every predicted change is identical,
    # e.g. the copy-previous baseline, which predicts zero change everywhere.
    constant = np.allclose(pred_change, pred_change[0], rtol=0, atol=1e-9)
    return {
        "n": int(len(actual)),
        "cos": float(cos.mean()),
        "MSE": float(np.mean((predicted - actual) ** 2)),
        "Spearman": None if constant else float(spearmanr(pred_change, gold_change).statistic),
    }


def score_files(gold_path: Path, pred_path: Path) -> dict:
    gold = load_npz(gold_path, ["words", "years", "vectors", "previous"])
    pred = load_npz(pred_path, ["words", "years", "vectors"])
    predicted = align(gold, pred)
    actual = gold["vectors"].astype(np.float64)
    previous = gold["previous"].astype(np.float64)

    results = {"overall": score(actual, predicted, previous), "by_year": {}}
    for year in np.unique(gold["years"]):
        mask = gold["years"] == year
        results["by_year"][int(year)] = score(actual[mask], predicted[mask], previous[mask])
    return results


def fmt_spearman(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, required=True, help="gold .npz file")
    parser.add_argument("--pred", type=Path, required=True, help="prediction .npz file")
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    args = parser.parse_args()

    results = score_files(args.gold, args.pred)
    if args.json:
        print(json.dumps(results, indent=2))
        return

    print(f"{'target':<8}{'rows':>8}{'cos':>9}{'MSE':>11}{'Spearman':>11}")
    for year, r in results["by_year"].items():
        print(f"{year:<8}{r['n']:>8,}{r['cos']:>9.4f}{r['MSE']:>11.6f}{fmt_spearman(r['Spearman']):>11}")
    r = results["overall"]
    print(f"{'all':<8}{r['n']:>8,}{r['cos']:>9.4f}{r['MSE']:>11.6f}{fmt_spearman(r['Spearman']):>11}")


if __name__ == "__main__":
    main()
