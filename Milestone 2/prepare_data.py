"""Build the embedding-forecasting dataset from the raw HistWords SGNS vectors.

Usage:
    python prepare_data.py --sgns-dir data/raw/sgns --out-dir data \
        [--m1-trajectories "../Milestone 1/data/histwords/semantic_trajectories.csv"]

--sgns-dir holds the unzipped eng-all_sgns.zip files {year}-w.npy and
{year}-vocab.pkl for 1800..1990. The script keeps the same words as Milestone 1
(ASCII alphabetic, with a non-zero vector in every decade) and writes:

    embeddings.npz  words (n,), years (20,), vectors (n, 20, 300) float32
    dev_gold.npz    gold rows for the dev target decade (1960)
    test_gold.npz   gold rows for the test target decades (1970, 1980, 1990)

Gold files hold words, years, vectors (actual target embedding) and previous
(actual embedding one decade earlier), the format score.py expects.

Other scripts import the split definitions and loaders below.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

YEARS = list(range(1800, 2000, 10))
# Each target decade is predicted from all actual embeddings before it.
TRAIN_TARGETS = list(range(1810, 1960, 10))   # 1810 .. 1950
DEV_TARGETS = [1960]
TEST_TARGETS = [1970, 1980, 1990]
SPLITS = {"train": TRAIN_TARGETS, "dev": DEV_TARGETS, "test": TEST_TARGETS}


def load_decade(sgns_dir: Path, year: int) -> tuple[np.ndarray, dict[str, int]]:
    """Return (vectors, word -> row index) for one decade."""
    with open(sgns_dir / f"{year}-vocab.pkl", "rb") as f:
        # The HistWords pickles were written by Python 2.
        vocab = pickle.load(f, encoding="latin1")
    vectors = np.load(sgns_dir / f"{year}-w.npy", mmap_mode="r")
    index = vocab if isinstance(vocab, dict) else {w: i for i, w in enumerate(vocab)}
    if len(index) != vectors.shape[0]:
        raise ValueError(f"{year}: {len(index)} vocab entries but {vectors.shape[0]} vectors")
    return vectors, index


def load_embeddings(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load embeddings.npz as (words, years, vectors[n_words, n_years, dim])."""
    with np.load(path, allow_pickle=False) as data:
        return data["words"], data["years"], data["vectors"]


def split_rows(words: np.ndarray, years: np.ndarray, vectors: np.ndarray,
               targets: list[int]) -> dict[str, np.ndarray]:
    """Gold rows (target-year-major order) for the given target decades."""
    year_pos = {int(y): i for i, y in enumerate(years)}
    parts = {"words": [], "years": [], "vectors": [], "previous": []}
    for target in targets:
        t = year_pos[target]
        parts["words"].append(words)
        parts["years"].append(np.full(len(words), target))
        parts["vectors"].append(vectors[:, t])
        parts["previous"].append(vectors[:, t - 1])
    return {k: np.concatenate(v) for k, v in parts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sgns-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--m1-trajectories", type=Path, default=None,
                        help="Milestone 1 semantic_trajectories.csv; if given, check the word list matches")
    args = parser.parse_args()

    decades = {y: load_decade(args.sgns_dir, y) for y in YEARS}
    common = set.intersection(*(set(idx) for _, idx in decades.values()))
    candidates = sorted(w for w in common if w.isascii() and w.isalpha())

    # Milestone 1 dropped any word whose cosine distance was undefined in some
    # interval, i.e. a zero or non-finite vector in some decade.
    # Filter one decade at a time to avoid holding all candidates for all decades.
    keep = np.ones(len(candidates), dtype=bool)
    for y in YEARS:
        vecs, index = decades[y]
        rows = np.asarray(vecs[[index[w] for w in candidates]])
        keep &= np.isfinite(rows).all(axis=1) & (np.linalg.norm(rows, axis=1) > 0)
    words = np.array([w for w, k in zip(candidates, keep) if k])
    vectors = np.stack([np.asarray(decades[y][0][[decades[y][1][w] for w in words]],
                                   dtype=np.float32) for y in YEARS], axis=1)
    print(f"Candidates: {len(candidates):,}; kept {len(words):,} words with valid vectors in all "
          f"{len(YEARS)} decades; array shape {vectors.shape}")

    if args.m1_trajectories is not None:
        m1_words = pd.read_csv(args.m1_trajectories, keep_default_na=False, usecols=["word"])["word"]
        if sorted(m1_words) != words.tolist():
            raise ValueError("Word list differs from Milestone 1's semantic_trajectories.csv")
        print("Word list matches Milestone 1.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_dir / "embeddings.npz", words=words, years=np.array(YEARS), vectors=vectors)
    for split in ["dev", "test"]:
        rows = split_rows(words, np.array(YEARS), vectors, SPLITS[split])
        np.savez(args.out_dir / f"{split}_gold.npz", **rows)
        print(f"{split}: {len(rows['words']):,} gold rows for targets {SPLITS[split]}")


if __name__ == "__main__":
    main()
