"""Exploration: which extension beats exponential smoothing?

Usage (from the Milestone 3 folder, cis5300 environment):
    python explore_extensions.py [--embeddings "../Milestone 2/data/embeddings.npz"] [--skip-mlp]

Compares candidate forecasters against the Milestone 2 strong baseline
(exponential smoothing, alpha = 0.3) by mean cosine similarity, using two
checks that never touch the test decades:

    dev     fit on targets 1820-1950, evaluate on 1960
    check   fit on targets 1820-1900, evaluate on 1910-1950 (averaged)

Candidates:
    holt        Holt's linear-trend smoothing (adds a drift direction)
    volatility  smoothing with alpha chosen per word-volatility quintile
    wordnet     smoothing with alpha chosen per linguistic category: function
                word (NLTK stopword), 1 / 2-4 / 5+ WordNet senses, or not in
                WordNet (needs nltk with the wordnet and stopwords data)
    ridge       linear map from [smoothed state, last embedding] to next embedding
    multiscale  ridge on smoothed states at several alphas + last embedding
    neighbors   ridge on [smoothed, last, mean of k nearest neighbours' smoothed states]
    mlp         small MLP residual on top of the ridge map, trained with cosine loss

Finally, a paired per-word bootstrap compares the neighbour model to smoothing
for each held-out decade.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Milestone 2"))
from prepare_data import load_embeddings  # noqa: E402

ALPHA = 0.3
DEFAULT_EMB = Path(__file__).resolve().parent.parent / "Milestone 2" / "data" / "embeddings.npz"


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def mean_cos(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(np.sum(unit(pred) * unit(actual), axis=-1)))


def smooth(V: np.ndarray, alpha: float) -> np.ndarray:
    """S[:, i] is the smoothed state after observing decade i."""
    S = np.empty_like(V)
    S[:, 0] = V[:, 0]
    for i in range(1, V.shape[1]):
        S[:, i] = alpha * V[:, i] + (1 - alpha) * S[:, i - 1]
    return S


class Explorer:
    def __init__(self, V: np.ndarray, years: np.ndarray):
        self.V = V
        self.pos = {int(y): i for i, y in enumerate(years)}
        self.S = smooth(V, ALPHA)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._neighbors: dict[tuple[int, int], np.ndarray] = {}
        p = self.pos
        self.dev = ([p[t] for t in range(1820, 1960, 10)], [p[1960]])
        self.check = ([p[t] for t in range(1820, 1910, 10)], [p[t] for t in range(1910, 1960, 10)])

    def score(self, forecast, eval_idx: list[int]) -> float:
        """forecast(i) returns predictions for decade index i from decades < i."""
        return float(np.mean([mean_cos(forecast(i), self.V[:, i]) for i in eval_idx]))

    def report(self, name: str, make_forecast) -> None:
        """make_forecast(fit_idx) returns a forecast function fit on those decades."""
        scores = [self.score(make_forecast(fit), ev) for fit, ev in (self.dev, self.check)]
        print(f"{name:<44} dev {scores[0]:.4f} | check {scores[1]:.4f}")

    # ---- candidates ------------------------------------------------------

    def smoothing(self, fit_idx):
        return lambda i: self.S[:, i - 1]

    def holt(self, alpha: float, beta: float):
        V = self.V
        level, trend = V[:, 0].copy(), np.zeros_like(V[:, 0])
        forecasts = {}
        for i in range(1, V.shape[1]):
            forecasts[i] = level + trend
            new_level = alpha * V[:, i] + (1 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1 - beta) * trend
            level = new_level
        return lambda fit_idx: (lambda i: forecasts[i])

    def grouped_alpha(self, fit_idx, group_at, n_groups: int, names: list[str] | None = None):
        """Smoothing with a separate alpha per word group.

        group_at(i) gives each word's group (0..n_groups-1) when forecasting
        decade i. Each group's alpha maximizes mean cosine on fit_idx.
        """
        V = self.V
        if not hasattr(self, "_states"):
            self._alphas = np.round(np.arange(0.05, 1.0001, 0.05), 2)
            self._states = {a: smooth(V, a) for a in self._alphas}
        best = []
        for g in range(n_groups):
            def group_score(a):
                vals = []
                for i in fit_idx:
                    m = group_at(i) == g
                    if m.any():
                        vals.append(np.sum(unit(self._states[a][m, i - 1]) * V[m, i], axis=-1).mean())
                return np.mean(vals)
            best.append(float(max(self._alphas, key=group_score)))
        if names is not None:
            print("    alpha per group: " + ", ".join(f"{n}={a:.2f}" for n, a in zip(names, best)))

        def forecast(i):
            stacked = np.stack([self._states[a][:, i - 1] for a in best])
            return stacked[group_at(i), np.arange(len(V))]
        return forecast

    def volatility_alpha(self, fit_idx, n_bins: int = 5):
        """Groups are quintiles of each word's mean past decade-to-decade change."""
        V = self.V
        change = 1 - np.sum(V[:, 1:] * V[:, :-1], axis=-1)       # change[:, i-1] = change into decade i

        def volatility(i):
            return change[:, :i - 1].mean(axis=1) if i > 1 else np.zeros(len(V))

        edges = np.quantile(np.concatenate([volatility(i) for i in fit_idx]),
                            np.linspace(0, 1, n_bins + 1)[1:-1])
        return self.grouped_alpha(fit_idx, lambda i: np.digitize(volatility(i), edges), n_bins)

    def wordnet_alpha(self, words: np.ndarray):
        """Groups are fixed linguistic categories from NLTK stopwords and WordNet sense counts."""
        from nltk.corpus import stopwords, wordnet

        function_words = set(stopwords.words("english"))

        def category(word: str) -> int:
            if word in function_words:
                return 0
            senses = len(wordnet.synsets(word))
            if senses == 0:
                return 4
            return 1 if senses == 1 else 2 if senses <= 4 else 3

        groups = np.array([category(str(w)) for w in words])
        names = [f"{n} ({(groups == g).sum()})" for g, n in
                 enumerate(["function", "1 sense", "2-4 senses", "5+ senses", "not in WordNet"])]
        return lambda fit_idx: self.grouped_alpha(fit_idx, lambda i: groups, 5, names)

    def ridge(self, features, lam: float):
        def make(fit_idx):
            d = features(fit_idx[0]).shape[1]
            XtX, XtY = np.zeros((d, d)), np.zeros((d, self.V.shape[2]))
            for i in fit_idx:
                X = features(i)
                XtX += X.T @ X
                XtY += X.T @ self.V[:, i]
            W = np.linalg.solve(XtX + lam * np.eye(d), XtY)
            return lambda i: features(i) @ W
        return make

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

    def mlp_residual(self, features, lam: float, hidden: int = 512, epochs: int = 30, seed: int = 0):
        def make(fit_idx):
            linear = self.ridge(features, lam)(fit_idx)
            torch.manual_seed(seed)
            X = torch.tensor(np.concatenate([features(i) for i in fit_idx]), dtype=torch.float32)
            base = torch.tensor(np.concatenate([linear(i) for i in fit_idx]), dtype=torch.float32)
            Y = torch.tensor(np.concatenate([self.V[:, i] for i in fit_idx]), dtype=torch.float32)
            net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(),
                                      torch.nn.Linear(hidden, Y.shape[1]))
            # Zero the last layer so training starts exactly at the ridge forecast.
            torch.nn.init.zeros_(net[2].weight)
            torch.nn.init.zeros_(net[2].bias)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
            for _ in range(epochs):
                for idx in torch.randperm(len(X)).split(512):
                    pred = base[idx] + net(X[idx])
                    loss = 1 - torch.nn.functional.cosine_similarity(pred, Y[idx]).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            net.eval()

            def forecast(i):
                with torch.no_grad():
                    x = torch.tensor(features(i), dtype=torch.float32)
                    return linear(i) + net(x).numpy()
            return forecast
        return make

    def paired_bootstrap(self, make_forecast, n_boot: int = 1000, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        for label, (fit_idx, eval_idx) in (("dev", self.dev), ("check", self.check)):
            forecast = make_forecast(fit_idx)
            for i in eval_idx:
                actual = self.V[:, i]
                gain = (np.sum(unit(forecast(i)) * actual, axis=-1)
                        - np.sum(unit(self.S[:, i - 1]) * actual, axis=-1))
                boots = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(n_boot)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                year = [y for y, p in self.pos.items() if p == i][0]
                print(f"  {label:<5} target {year}: gain {gain.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
                      f"  words improved {100 * (gain > 0).mean():.0f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    parser.add_argument("--skip-mlp", action="store_true", help="skip the slower MLP experiment")
    args = parser.parse_args()

    words, years, vectors = load_embeddings(args.embeddings)
    ex = Explorer(vectors.astype(np.float64), years)
    S, V = ex.S, ex.V

    ex.report("exponential smoothing (M2 strong baseline)", ex.smoothing)
    for beta in (0.05, 0.2):
        ex.report(f"holt alpha=0.3 beta={beta}", ex.holt(ALPHA, beta))
    ex.report("volatility-adaptive alpha", ex.volatility_alpha)
    print("  WordNet-category alpha (fit on dev split, then check split):")
    ex.report("WordNet-category alpha", ex.wordnet_alpha(words))
    base_feats = lambda i: np.hstack([S[:, i - 1], V[:, i - 1]])
    for lam in (1, 10, 100):
        ex.report(f"ridge [smoothed, last] lam={lam}", ex.ridge(base_feats, lam))
    scales = (0.1, 0.3, 0.7)
    multi = {a: smooth(V, a) for a in scales}
    ex.report(f"multiscale ridge alphas={scales}",
              ex.ridge(lambda i: np.hstack([multi[a][:, i - 1] for a in scales] + [V[:, i - 1]]), 10))
    for k in (5, 10, 25, 50):
        feats = lambda i, k=k: np.hstack([S[:, i - 1], V[:, i - 1], ex.neighbor_mean(i, k)])
        ex.report(f"ridge [smoothed, last, neighbours k={k}]", ex.ridge(feats, 10))
    if not args.skip_mlp:
        ex.report("ridge [smoothed, last] + MLP residual", ex.mlp_residual(base_feats, 10))

    print("\nPaired per-word gain over exponential smoothing, neighbours k=25:")
    best_feats = lambda i: np.hstack([S[:, i - 1], V[:, i - 1], ex.neighbor_mean(i, 25)])
    ex.paired_bootstrap(ex.ridge(best_feats, 10))


if __name__ == "__main__":
    main()
