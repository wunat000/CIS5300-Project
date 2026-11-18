"""Strong baseline: exponential smoothing of a word's embedding history.

Usage:
    python strong-baseline.py --embeddings data/embeddings.npz --out-dir output

Each decade's embedding is a noisy estimate of a word's meaning, so averaging
recent decades should forecast the next one better than copying only the last.
Simple exponential smoothing (Brown, 1956) keeps a running average

    s_1800 = v_1800
    s_t    = alpha * v_t + (1 - alpha) * s_{t-10}

and forecasts the next decade as s_{t-1}, rescaled to unit length because all
HistWords vectors have unit length. Older decades get geometrically smaller
weights. alpha = 1 is exactly the copy-previous baseline.

The single parameter alpha is chosen from a grid by mean cosine similarity on
the dev decade (1960, forecast from 1800-1950), then frozen for test (1970,
1980, 1990, each forecast from all actual embeddings before it). Training
decades are not needed for fitting; their scores are logged as a robustness
check.

Outputs in --out-dir: strong_dev.npz, strong_test.npz (score.py format) and
strong_search.json (cosine for every alpha on train and dev decades).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare_data import DEV_TARGETS, TEST_TARGETS, TRAIN_TARGETS, load_embeddings

ALPHA_GRID = [round(a, 2) for a in np.arange(0.05, 1.0001, 0.05)]


def smoothed_forecasts(vectors: np.ndarray, alpha: float) -> np.ndarray:
    """Forecast for every decade from the decades before it.

    vectors: (n_words, n_decades, dim). Returns an array of the same shape
    where entry [:, i] is the unit-length forecast for decade i made from
    decades 0..i-1. Entry [:, 0] has no history and is left as NaN.
    """
    forecasts = np.full_like(vectors, np.nan)
    state = vectors[:, 0].copy()
    for i in range(1, vectors.shape[1]):
        forecasts[:, i] = state / np.linalg.norm(state, axis=1, keepdims=True)
        state = alpha * vectors[:, i] + (1 - alpha) * state
    return forecasts


def mean_cosine(pred: np.ndarray, actual: np.ndarray) -> float:
    """Mean row-wise cosine; pred is already unit length, so normalize actual only."""
    actual = actual / np.linalg.norm(actual, axis=-1, keepdims=True)
    return float(np.mean(np.sum(pred * actual, axis=-1)))


def save_predictions(path: Path, words: np.ndarray, targets: list[int], preds: np.ndarray) -> None:
    """Write target-year-major rows, the same order as prepare_data.split_rows."""
    np.savez(path,
             words=np.concatenate([words] * len(targets)),
             years=np.concatenate([np.full(len(words), t) for t in targets]),
             vectors=np.concatenate([preds[:, j] for j in range(len(targets))]).astype(np.float32))
    print(f"Wrote {len(words) * len(targets):,} predictions to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, required=True, help="embeddings.npz")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    words, years, vectors = load_embeddings(args.embeddings)
    vectors = vectors.astype(np.float64)
    pos = {int(y): i for i, y in enumerate(years)}
    train_idx = [pos[t] for t in TRAIN_TARGETS]
    dev_idx = pos[DEV_TARGETS[0]]

    search = []
    for alpha in ALPHA_GRID:
        fc = smoothed_forecasts(vectors, alpha)
        train_cos = mean_cosine(fc[:, train_idx], vectors[:, train_idx])
        dev_cos = mean_cosine(fc[:, dev_idx], vectors[:, dev_idx])
        search.append({"alpha": alpha, "train_cos": train_cos, "dev_cos": dev_cos})
        print(f"alpha={alpha:.2f}  train cos {train_cos:.4f}  dev cos {dev_cos:.4f}")

    best = max(search, key=lambda r: r["dev_cos"])
    alpha = best["alpha"]
    print(f"Selected alpha = {alpha} (dev cos {best['dev_cos']:.4f})")

    # Every forecast at decade i uses only decades 0..i-1, so the test
    # forecasts below never see their own target decade.
    fc = smoothed_forecasts(vectors, alpha)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_predictions(args.out_dir / "strong_dev.npz", words, DEV_TARGETS, fc[:, [dev_idx]])
    save_predictions(args.out_dir / "strong_test.npz", words, TEST_TARGETS,
                     fc[:, [pos[t] for t in TEST_TARGETS]])
    with open(args.out_dir / "strong_search.json", "w") as f:
        json.dump({"selected_alpha": alpha, "grid": search}, f, indent=2)
    print(f"Wrote search results to {args.out_dir / 'strong_search.json'}")


if __name__ == "__main__":
    main()
