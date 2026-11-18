"""Simple baseline: predict that a word's next embedding equals its current one.

Usage:
    python simple-baseline.py --embeddings data/embeddings.npz --split dev|test --out PRED.npz

For each target decade t, the prediction is the actual embedding at t - 10.
This is the "no semantic change" (persistence) forecast. It needs no training.
The output .npz (words, years, vectors) can be scored with score.py.
"""

import argparse
from pathlib import Path

import numpy as np

from prepare_data import SPLITS, load_embeddings, split_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, required=True, help="embeddings.npz")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--out", type=Path, required=True, help="where to write predictions")
    args = parser.parse_args()

    words, years, vectors = load_embeddings(args.embeddings)
    rows = split_rows(words, years, vectors, SPLITS[args.split])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, words=rows["words"], years=rows["years"], vectors=rows["previous"])
    print(f"Wrote {len(rows['words']):,} copy-previous predictions for {args.split} to {args.out}")


if __name__ == "__main__":
    main()
