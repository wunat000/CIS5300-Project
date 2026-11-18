# Evaluation

## Task

Each word *w* has a 300-dimensional HistWords SGNS embedding $\mathbf{v}_{w,t}$ for every decade
*t* from 1800 to 1990 (Hamilton et al., 2016). A system receives a word's actual embeddings for all
decades before *t* and outputs a forecast $\hat{\mathbf{v}}_{w,t}$ of its embedding in decade *t*.

| Split | Target decade(s) | Inputs per forecast | Rows |
|---|---|---|---:|
| Train | 1810, 1820, ..., 1950 | 1800 up to the decade before the target | 12,599 words x 15 |
| Dev | 1960 | 1800-1950 | 12,599 |
| Test | 1970, 1980, 1990 | 1800-1960, 1800-1970, 1800-1980 | 37,797 |

All splits use the same 12,599 words as Milestone 1. All HistWords vectors have unit length.

## Metrics

`score.py` reports each metric over all rows and separately for each target decade.

**Mean cosine similarity** (headline metric, higher is better):

$$\mathrm{cos} = \frac{1}{N}\sum_{(w,t)} \frac{\hat{\mathbf{v}}_{w,t} \cdot \mathbf{v}_{w,t}}{\lVert\hat{\mathbf{v}}_{w,t}\rVert\,\lVert\mathbf{v}_{w,t}\rVert}$$

This measures whether the forecast points in the same direction as the actual embedding, which is what
encodes a word's meaning in embedding space. Cosine is the standard similarity for comparing word
embeddings across time (Hamilton et al., 2016). Tsakalidis and Liakata (2020), whose LSTM model we compare
against in `lstm-baseline.md`, use the average cosine similarity between predicted and actual embeddings both
to select hyperparameters and to evaluate. A value of 1 is a perfect forecast; it ignores vector length.
[Wikipedia: Cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity).

**Mean squared error** (lower is better), averaged over rows and the *d* = 300 dimensions:

$$\mathrm{MSE} = \frac{1}{N d}\sum_{(w,t)} \lVert\hat{\mathbf{v}}_{w,t} - \mathbf{v}_{w,t}\rVert_2^2$$

This is the loss the LSTM model is trained on. Because the gold vectors have unit length, a forecast
of unit length has $\mathrm{MSE} = 2(1-\mathrm{cos})/d$, so the two metrics agree. They diverge when a
model predicts shorter vectors: shrinking a forecast toward the origin can lower MSE without improving
its direction. [Wikipedia: Mean squared error](https://en.wikipedia.org/wiki/Mean_squared_error).

**Spearman correlation of predicted change** (secondary, higher is better). Each forecast implies how much
the word will change from the previous decade, $\widehat{\Delta}_{w,t} = 1 - \cos(\hat{\mathbf{v}}_{w,t}, \mathbf{v}_{w,t-1})$,
while the actual change is $\Delta_{w,t} = 1 - \cos(\mathbf{v}_{w,t}, \mathbf{v}_{w,t-1})$. This is Hamilton et al.'s
measure of semantic change and the value Milestone 1 stored as `actual_change`. We report the Spearman rank correlation
between $\widehat{\Delta}$ and $\Delta$: does the system correctly rank which words will change most? Spearman
correlation is the official metric of the graded semantic change task in SemEval-2020 Task 1 (Schlechtweg et al., 2020).
It is undefined when every predicted change is equal. This happens for the copy-previous baseline, which predicts zero change for
every word. [Wikipedia: Spearman's rank correlation coefficient](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient).

## Preparing the data

All scripts run from the `Milestone 2/` folder in the `cis5300` conda environment (numpy, pandas, scipy,
scikit-learn, pytorch). The raw embeddings are not in the repository (6.5 GB unzipped). To rebuild them:

```bash
mkdir -p data/raw && cd data/raw
# Official HistWords download, linked from https://github.com/williamleif/histwords (1.69 GB)
curl -L --fail -C - -o eng-all_sgns.zip https://snap.stanford.edu/historical_embeddings/eng-all_sgns.zip
unzip -q -n eng-all_sgns.zip      # creates sgns/{year}-w.npy and sgns/{year}-vocab.pkl
cd ../..
python prepare_data.py --sgns-dir data/raw/sgns --out-dir data \
    --m1-trajectories "../Milestone 1/data/histwords/semantic_trajectories.csv"
```

`prepare_data.py` keeps the Milestone 1 words: ASCII alphabetic words with a non-zero vector in every
decade. It checks that the word list matches Milestone 1 and writes `data/embeddings.npz` (12,599 x 20 x 300),
`data/dev_gold.npz` and `data/test_gold.npz`.

## File format

Gold and prediction files are NumPy `.npz` archives with one row per (word, target decade):

| Array | Shape | Gold | Prediction |
|---|---|---|---|
| `words` | (n,) str | yes | yes |
| `years` | (n,) int, target decade | yes | yes |
| `vectors` | (n, 300) float | actual embedding | predicted embedding |
| `previous` | (n, 300) float | actual embedding one decade earlier | not needed |

Rows are matched on (word, year), so row order does not matter. The script stops with an error if a
gold row has no prediction, a (word, year) pair is predicted twice, the dimensions differ, or a
prediction contains NaN or infinity.

## How to run

```bash
python score.py --gold data/test_gold.npz --pred output/simple_test.npz
```

Example output (the copy-previous baseline on test):

```
target      rows      cos        MSE   Spearman
1970      12,599   0.6068   0.002622  undefined
1980      12,599   0.5903   0.002731  undefined
1990      12,599   0.5817   0.002789  undefined
all       37,797   0.5929   0.002714  undefined
```

Add `--json` for machine-readable output with the same numbers.

## References

- Hamilton, W. L., Leskovec, J., & Jurafsky, D. (2016). Diachronic word embeddings reveal statistical laws of semantic change. *ACL*.
- Schlechtweg, D., McGillivray, B., Hengchen, S., Dubossarsky, H., & Tahmasebi, N. (2020). SemEval-2020 Task 1: Unsupervised lexical semantic change detection. *SemEval*.
- Tsakalidis, A., & Liakata, M. (2020). Sequential modelling of the evolution of word representations for semantic change detection. *EMNLP*. (arXiv preprint: Autoencoding word representations through time for semantic change detection, arXiv:2004.13703.)
