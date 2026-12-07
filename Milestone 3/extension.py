"""Extension: learned linear correction of exponential smoothing with semantic neighbours.

Usage (from the Milestone 3 folder, cis5300 environment):
    python extension.py --out-dir output [--k K --lam LAM] [--device auto]

Forecast for word w and decade t (all inputs are from decades before t):

    x_{w,t} = [ s_{w,t-1} ; v_{w,t-1} ; n_{w,t-1} ]          (900 numbers)
    v_hat   = x_{w,t} W                                       (W is 900 x 300)

    s  smoothed embedding (exponential smoothing, alpha = 0.3, the M2 strong baseline)
    v  last observed embedding
    n  mean of the unit smoothed states of w's k nearest neighbours, by cosine
       between smoothed states at decade t-1

W is fit by ridge regression (penalty lam) on every (word, decade) pair in the
fitting decades. k = 0 drops the neighbour block (ablation).

Hyperparameters: k in {0, 5, 10, 25, 50} and lam in {1, 10, 100} are chosen by
mean cosine on dev (forecast 1960, W fit on targets 1810-1950), unless --k and
--lam are given.

Test predictions, two ways:
    rolling  (main) refit W on all targets before each test decade:
             1970 from targets <= 1960, 1980 from <= 1970, 1990 from <= 1980
    frozen   fit W once on targets <= 1960 and use it for all test decades

Outputs in --out-dir: extension_dev.npz, extension_test.npz (rolling),
extension_frozen_test.npz (score.py format), extension_config.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

M2 = Path(__file__).resolve().parent.parent / "Milestone 2"
sys.path.insert(0, str(M2))
from prepare_data import DEV_TARGETS, TEST_TARGETS, TRAIN_TARGETS, load_embeddings  # noqa: E402

ALPHA = 0.3                      # selected on dev in Milestone 2
K_GRID = [0, 5, 10, 25, 50]
LAM_GRID = [1.0, 10.0, 100.0]


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def smooth(V: np.ndarray, alpha: float) -> np.ndarray:
    """S[:, i] is the smoothed state after observing decade i."""
    S = np.empty_like(V)
    S[:, 0] = V[:, 0]
    for i in range(1, V.shape[1]):
        S[:, i] = alpha * V[:, i] + (1 - alpha) * S[:, i - 1]
    return S


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Features:
    """Builds the 900-dim input for every word when forecasting decade index i."""

    def __init__(self, V: np.ndarray, device: torch.device):
        self.V = V
        self.S = smooth(V, ALPHA)
        self.device = device
        self._neighbors: dict[tuple[int, int], np.ndarray] = {}

    def neighbor_mean(self, i: int, k: int) -> np.ndarray:
        """Mean unit smoothed state of each word's k nearest neighbours at decade i-1."""
        if (i, k) not in self._neighbors:
            U = torch.tensor(unit(self.S[:, i - 1]), dtype=torch.float32, device=self.device)
            chunks = []
            for block in U.split(2048):
                idx = (block @ U.T).topk(k + 1, dim=1).indices[:, 1:]   # drop the word itself
                chunks.append(U[idx].mean(dim=1))
            self._neighbors[(i, k)] = torch.cat(chunks).cpu().numpy().astype(np.float64)
        return self._neighbors[(i, k)]

    def __call__(self, i: int, k: int) -> np.ndarray:
        blocks = [self.S[:, i - 1], self.V[:, i - 1]]
        if k > 0:
            blocks.append(self.neighbor_mean(i, k))
        return np.hstack(blocks)


def fit(feats: Features, V: np.ndarray, fit_idx: list[int], k: int, lam: float) -> np.ndarray:
    """Ridge regression from features to next embedding, accumulated decade by decade."""
    d = feats(fit_idx[0], k).shape[1]
    XtX, XtY = np.zeros((d, d)), np.zeros((d, V.shape[2]))
    for i in fit_idx:
        X = feats(i, k)
        XtX += X.T @ X
        XtY += X.T @ V[:, i]
    return np.linalg.solve(XtX + lam * np.eye(d), XtY)


def row_cos(pred: np.ndarray, actual: np.ndarray) -> np.ndarray:
    return np.sum(unit(pred) * unit(actual), axis=-1)


def save_predictions(path: Path, words: np.ndarray, targets: list[int], preds: list[np.ndarray]) -> None:
    """Write target-year-major rows, the same order as prepare_data.split_rows.

    Ridge forecasts are shrunk toward the origin (median length about 0.7), which
    lowers MSE without improving direction. Like the smoothing baseline, we
    rescale to unit length, the length of every gold vector. Cosine and
    Spearman are unaffected; MSE becomes comparable across systems.
    """
    np.savez(path,
             words=np.concatenate([words] * len(targets)),
             years=np.concatenate([np.full(len(words), t) for t in targets]),
             vectors=unit(np.concatenate(preds)).astype(np.float32))
    print(f"Wrote {len(words) * len(targets):,} predictions to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, default=M2 / "data" / "embeddings.npz")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=None, help="neighbours; skips the grid with --lam")
    parser.add_argument("--lam", type=float, default=None, help="ridge penalty; skips the grid with --k")
    parser.add_argument("--device", default="auto", help="for the neighbour search: auto, cpu, mps, cuda")
    args = parser.parse_args()
    if (args.k is None) != (args.lam is None):
        parser.error("give both --k and --lam, or neither")

    words, years, vectors = load_embeddings(args.embeddings)
    V = vectors.astype(np.float64)
    pos = {int(y): i for i, y in enumerate(years)}
    feats = Features(V, pick_device(args.device))
    train_idx = [pos[t] for t in TRAIN_TARGETS]
    dev_i = pos[DEV_TARGETS[0]]

    grid = []
    if args.k is None:
        for k in K_GRID:
            for lam in LAM_GRID:
                W = fit(feats, V, train_idx, k, lam)
                dev_cos = float(row_cos(feats(dev_i, k) @ W, V[:, dev_i]).mean())
                grid.append({"k": k, "lam": lam, "dev_cos": dev_cos})
                print(f"k={k:<3d} lam={lam:<6g} dev cos {dev_cos:.4f}")
        best = max(grid, key=lambda g: g["dev_cos"])
        k, lam = best["k"], best["lam"]
    else:
        k, lam = args.k, args.lam
    print(f"Using k={k}, lam={lam}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    W_train = fit(feats, V, train_idx, k, lam)
    dev_pred = feats(dev_i, k) @ W_train
    dev_cos = float(row_cos(dev_pred, V[:, dev_i]).mean())
    save_predictions(args.out_dir / "extension_dev.npz", words, DEV_TARGETS, [dev_pred])

    # Rolling: before forecasting each test decade, refit on every earlier target.
    rolling, frozen = [], []
    W_frozen = fit(feats, V, [pos[t] for t in TRAIN_TARGETS + DEV_TARGETS], k, lam)
    for t in TEST_TARGETS:
        i = pos[t]
        W_roll = fit(feats, V, list(range(1, i)), k, lam)
        rolling.append(feats(i, k) @ W_roll)
        frozen.append(feats(i, k) @ W_frozen)
    save_predictions(args.out_dir / "extension_test.npz", words, TEST_TARGETS, rolling)
    save_predictions(args.out_dir / "extension_frozen_test.npz", words, TEST_TARGETS, frozen)

    # Paired comparison with exponential smoothing, per test decade (rolling model).
    rng = np.random.default_rng(0)
    comparison = []
    print("\nGain over exponential smoothing (rolling model), paired by word:")
    for t, pred in zip(TEST_TARGETS, rolling):
        i = pos[t]
        gain = row_cos(pred, V[:, i]) - row_cos(feats.S[:, i - 1], V[:, i])
        boots = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(1000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        comparison.append({"target": t, "gain": float(gain.mean()), "ci95": [float(lo), float(hi)],
                           "share_improved": float((gain > 0).mean())})
        print(f"  {t}: {gain.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  words improved {100 * (gain > 0).mean():.0f}%")

    with open(args.out_dir / "extension_config.json", "w") as f:
        json.dump({"alpha": ALPHA, "k": k, "lam": lam, "dev_cos": dev_cos, "grid": grid,
                   "test_gain_vs_smoothing": comparison}, f, indent=2)
    print(f"Wrote configuration to {args.out_dir / 'extension_config.json'}")


if __name__ == "__main__":
    main()
