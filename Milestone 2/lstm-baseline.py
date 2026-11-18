"""Comparison model: LSTM encoder-decoder that forecasts a word's next embedding.

This was the first strong-baseline attempt; it did not beat copy-previous on
cosine similarity (see lstm-baseline.md). strong-baseline.py is the current one.

Adapted from the future-prediction model (seq2seq_f) of Tsakalidis & Liakata
(2020): a two-layer LSTM encoder reads a word's embeddings for decades
0..t-1, its final state is fed to a two-layer LSTM decoder, and a dense layer
outputs the predicted embedding for decade t. Trained with MSE and Adam
(lr 0.001). Hyperparameters are drawn at random from the paper's grid and
selected by mean cosine similarity on the dev decade.

Usage:
    python lstm-baseline.py --embeddings data/embeddings.npz --out-dir output \
        [--trials 25] [--device auto] [--seed 0]

Data use (see prepare_data.py for the split constants):
    train  predict 1810 from 1800, 1820 from 1800-1810, ..., 1950 from 1800-1940
    dev    predict 1960 from 1800-1950; used only to pick hyperparameters/epochs
    test   the selected model is frozen and predicts 1970, 1980 and 1990, each
           from the actual embeddings of all earlier decades

Outputs in --out-dir:
    lstm_dev.npz, lstm_test.npz  predictions in score.py format
    lstm_model.pt                  selected model weights and settings
    lstm_search.json               every trial's settings and dev scores
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from prepare_data import DEV_TARGETS, TEST_TARGETS, TRAIN_TARGETS, load_embeddings

# Search space from Tsakalidis & Liakata (2020), Appendix A.
GRID = {
    "enc0": [32, 64, 128, 256, 512],
    "enc1": [32, 64],
    "dec0": [32, 64],
    "dec1": [32, 64, 128, 256, 512],
    "dropout": [0.1, 0.25, 0.5],
    "batch_size": [32, 64, 128, 256, 512, 1024],
}
# Their epoch grid. One run to the largest value, checked at each grid value,
# is equivalent to trying each value separately.
EPOCH_CHECKPOINTS = [10, 20, 30, 40, 50]
LEARNING_RATE = 1e-3


class Seq2SeqForecaster(nn.Module):
    """Two-layer LSTM encoder + two-layer LSTM decoder + dense output layer."""

    def __init__(self, dim: int, enc0: int, enc1: int, dec0: int, dec1: int, dropout: float):
        super().__init__()
        self.enc0 = nn.LSTM(dim, enc0, batch_first=True)
        self.enc1 = nn.LSTM(enc0, enc1, batch_first=True)
        self.dec0 = nn.LSTM(enc1, dec0, batch_first=True)
        self.dec1 = nn.LSTM(dec0, dec1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(dec1, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, L, dim) inputs to (batch, L, dim) one-step-ahead forecasts.

        Output position s is the forecast for decade s + 1 given decades 0..s.
        The encoder is unidirectional, so its output at s is exactly the
        encoding of the prefix 0..s; one pass yields every prefix's encoding.
        """
        h, _ = self.enc0(x)
        h, _ = self.enc1(self.drop(h))
        h = self.drop(h)
        batch, length, hidden = h.shape
        # Decode each prefix encoding separately for one future step, with a
        # fresh (zero) decoder state, as the paper's decoder receives the
        # repeated encoded state.
        z = h.reshape(batch * length, 1, hidden)
        d, _ = self.dec0(z)
        d, _ = self.dec1(self.drop(d))
        return self.out(self.drop(d[:, 0])).reshape(batch, length, -1)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def forecast(model: nn.Module, inputs: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
    """Run the model in eval mode over all words, in chunks."""
    model.eval()
    return torch.cat([model(inputs[i:i + batch_size]) for i in range(0, len(inputs), batch_size)])


def mean_cosine(pred: torch.Tensor, actual: torch.Tensor) -> float:
    return nn.functional.cosine_similarity(pred, actual, dim=-1).mean().item()


def train_trial(params: dict, data: dict, device: torch.device, seed: int, log_prefix: str):
    """Train one configuration; return (best dev cos, best epoch, best state, history)."""
    torch.manual_seed(seed)
    model = Seq2SeqForecaster(data["dim"], params["enc0"], params["enc1"],
                              params["dec0"], params["dec1"], params["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    x, y = data["train_x"], data["train_y"]
    generator = torch.Generator().manual_seed(seed)

    best = (-np.inf, None, None)
    history = []
    for epoch in range(1, max(EPOCH_CHECKPOINTS) + 1):
        model.train()
        total, count = 0.0, 0
        for idx in torch.randperm(len(x), generator=generator).split(params["batch_size"]):
            idx = idx.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
            count += len(idx)
        if epoch in EPOCH_CHECKPOINTS:
            dev_pred = forecast(model, data["dev_x"])[:, -1]
            dev_cos = mean_cosine(dev_pred, data["dev_y"])
            history.append({"epoch": epoch, "train_MSE": total / count, "dev_cos": dev_cos})
            print(f"{log_prefix} epoch {epoch:2d}  train MSE {total / count:.6f}  dev cos {dev_cos:.4f}")
            if dev_cos > best[0]:
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best = (dev_cos, epoch, state)
    return best[0], best[1], best[2], history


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
    parser.add_argument("--trials", type=int, default=25,
                        help="random-search trials (the paper used 25)")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"Device: {device}")

    words, years, vectors = load_embeddings(args.embeddings)
    pos = {int(y): i for i, y in enumerate(years)}
    emb = torch.from_numpy(vectors).float().to(device)       # (n_words, 20, dim)

    first, last = pos[TRAIN_TARGETS[0]], pos[TRAIN_TARGETS[-1]]
    dev_t = pos[DEV_TARGETS[0]]
    test_ts = [pos[t] for t in TEST_TARGETS]
    data = {
        "dim": emb.shape[2],
        # Inputs 1800..1940, targets 1810..1950 (position s predicts s + 1).
        "train_x": emb[:, :last], "train_y": emb[:, first:last + 1],
        # Inputs 1800..1950; the last output is the 1960 forecast.
        "dev_x": emb[:, :dev_t], "dev_y": emb[:, dev_t],
    }
    assert data["train_x"].shape[1] == data["train_y"].shape[1] == len(TRAIN_TARGETS)

    rng = np.random.default_rng(args.seed)
    trials = []
    best = None
    for trial in range(args.trials):
        params = {k: v[rng.integers(len(v))] for k, v in GRID.items()}
        params = {k: (float(v) if k == "dropout" else int(v)) for k, v in params.items()}
        start = time.time()
        dev_cos, epoch, state, history = train_trial(
            params, data, device, seed=args.seed + trial, log_prefix=f"[trial {trial:2d}]")
        record = {"trial": trial, **params, "best_epoch": epoch, "dev_cos": dev_cos,
                  "history": history, "seconds": round(time.time() - start, 1)}
        trials.append(record)
        print(f"[trial {trial:2d}] {params} -> best dev cos {dev_cos:.4f} at epoch {epoch} "
              f"({record['seconds']}s)")
        if best is None or dev_cos > best[0]["dev_cos"]:
            best = (record, state)

    record, state = best
    print(f"Selected trial {record['trial']} (epoch {record['best_epoch']}, dev cos {record['dev_cos']:.4f})")

    model = Seq2SeqForecaster(data["dim"], record["enc0"], record["enc1"],
                              record["dec0"], record["dec1"], record["dropout"]).to(device)
    model.load_state_dict(state)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev_pred = forecast(model, data["dev_x"])[:, -1:].cpu().numpy()
    save_predictions(args.out_dir / "lstm_dev.npz", words, DEV_TARGETS, dev_pred)

    # Frozen model; inputs 1800..1980. Output position s forecasts decade s + 1
    # from decades 0..s only, so the 1970 forecast never sees 1970 or later.
    test_out = forecast(model, emb[:, :test_ts[-1]])
    test_pred = test_out[:, [t - 1 for t in test_ts]].cpu().numpy()
    save_predictions(args.out_dir / "lstm_test.npz", words, TEST_TARGETS, test_pred)

    torch.save({"params": {k: record[k] for k in GRID}, "epochs": record["best_epoch"],
                "state_dict": state}, args.out_dir / "lstm_model.pt")
    with open(args.out_dir / "lstm_search.json", "w") as f:
        json.dump({"seed": args.seed, "device": str(device), "selected_trial": record["trial"],
                   "trials": trials}, f, indent=2)
    print(f"Wrote model and search log to {args.out_dir}")


if __name__ == "__main__":
    main()
