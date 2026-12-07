# Extension: learned linear correction with semantic neighbors

The Milestone 3 extension improves on the Milestone 2 strong baseline (exponential smoothing). The
method, results and discussion are in [`report/milestone3_report.pdf`](report/milestone3_report.pdf).
This file explains how to run the code.

## What it does

For word *w* and target decade *t*, the forecast is

$$\hat{\mathbf{v}}_{w,t} = \frac{\mathbf{x}_{w,t} W}{\lVert \mathbf{x}_{w,t} W \rVert}, \qquad \mathbf{x}_{w,t} = [\,\mathbf{s}_{w,t-1};\ \mathbf{v}_{w,t-1};\ \mathbf{n}_{w,t-1}\,]$$

- $\mathbf{s}$ is the word's exponentially smoothed embedding (alpha = 0.3, from Milestone 2).
- $\mathbf{v}$ is its last observed embedding.
- $\mathbf{n}$ is the mean smoothed embedding of its *k* nearest neighbors at decade *t*-1.

*W* (900 x 300) is a single matrix shared by all words, fit by ridge regression with penalty lambda. Every input
comes from decades before *t*.

- **Hyperparameters:** *k* in {0, 5, 10, 25, 50} and lambda in {1, 10, 100} are chosen by mean cosine on dev (forecast
  1960 with *W* fit on targets 1810-1950). The result is *k* = 50, lambda = 10.
- **Test, rolling (main result):** *W* is refit before each test decade on all earlier targets: 1970 from
  targets up to 1960, 1980 up to 1970, 1990 up to 1980.
- **Test, frozen (comparison):** *W* is fit once on targets up to 1960 and used for all three test decades.

## Requirements

- The `cis5300` conda environment (numpy, scipy, pytorch).
- The Milestone 2 data: `../Milestone 2/data/embeddings.npz` and the gold files. Build them by following
  "Preparing the data" in `../Milestone 2/scoring.md`.
- `extension.py` imports `prepare_data.py` from `../Milestone 2/`, so keep the two folders side by side.
- `explore_extensions.py` also needs `nltk` with the WordNet and stopwords data, for the WordNet-category candidate:
  ```bash
  conda install -n cis5300 -c conda-forge nltk
  python -c "import nltk; nltk.download('wordnet'); nltk.download('stopwords')"
  ```

## How to run

From the `Milestone 3/` folder:

```bash
# Main model: dev grid search, dev predictions, rolling and frozen test predictions (about 1 minute)
python extension.py --out-dir output

# Ablation without neighbors, using the best lambda for k = 0 from the same dev grid
python extension.py --out-dir output/ablation_no_neighbors --k 0 --lam 10

# Score with the Milestone 2 scorer
python "../Milestone 2/score.py" --gold "../Milestone 2/data/dev_gold.npz"  --pred output/extension_dev.npz
python "../Milestone 2/score.py" --gold "../Milestone 2/data/test_gold.npz" --pred output/extension_test.npz
python "../Milestone 2/score.py" --gold "../Milestone 2/data/test_gold.npz" --pred output/extension_frozen_test.npz
```

Options:

| Flag | Meaning |
|---|---|
| `--out-dir DIR` | where to write outputs (required) |
| `--k K --lam LAM` | skip the grid search and use these values (give both or neither) |
| `--device auto\|cpu\|mps\|cuda` | device for the nearest-neighbor search (default `auto`) |
| `--embeddings PATH` | defaults to `../Milestone 2/data/embeddings.npz` |

Outputs in `--out-dir`:

| File | Contents |
|---|---|
| `extension_dev.npz` | 1960 forecasts, in `score.py` format |
| `extension_test.npz` | 1970, 1980, 1990 forecasts from the rolling model (the main result) |
| `extension_frozen_test.npz` | the same from the frozen model |
| `extension_config.json` | dev grid, selected *k* and lambda, and paired bootstrap gains over smoothing per test decade |

The script also prints each test decade's gain over exponential smoothing, with a 95% bootstrap confidence interval.

## Example output

Scoring the rolling model on test:

```
target      rows      cos        MSE   Spearman
1970      12,599   0.6843   0.002105     0.9169
1980      12,599   0.6669   0.002221     0.9159
1990      12,599   0.6606   0.002263     0.9200
all       37,797   0.6706   0.002196     0.9154
```

Gain over exponential smoothing, printed by `extension.py`:

```
  1970: +0.0163  95% CI [+0.0161, +0.0166]  words improved 91%
  1980: +0.0179  95% CI [+0.0176, +0.0181]  words improved 91%
  1990: +0.0180  95% CI [+0.0177, +0.0183]  words improved 91%
```

| System | Dev cos | Test cos |
|---|---:|---:|
| Exponential smoothing (M2 strong baseline) | 0.6874 | 0.6532 |
| Linear map, no neighbors (rolling) | 0.6994 | 0.6674 |
| Linear map + neighbors, frozen | 0.7022 | 0.6677 |
| **Linear map + neighbors, rolling** | **0.7022** | **0.6706** |

## Exploration script

`explore_extensions.py` compares all the candidate extensions we considered. It uses only dev and the training
decades, never test: Holt's trend smoothing, volatility-based and WordNet-category alpha, ridge variants,
multi-scale smoothing, neighbor features and an MLP correction.

```bash
python explore_extensions.py              # about 6 minutes
python explore_extensions.py --skip-mlp   # much faster
```

Its full output is saved in `explore_extensions.log`. The exploration fits on targets from 1820 onward, while
`extension.py` also uses 1810, so their dev numbers differ by about 0.0003.

## Files

- `extension.py`: the extension.
- `explore_extensions.py`, `explore_extensions.log`: the candidate comparison.
- `output/`: logs and configs are tracked in git; the prediction `.npz` files are not (about 215 MB). Regenerate them with the commands above.
- `report/milestone3_report.tex`, `.pdf`: the one-page report.
