# Strong baseline: exponential smoothing of embeddings

## Method

A word's embedding in any one decade is a noisy estimate of its meaning. It is trained on a finite
sample of text, and Dubossarsky et al. (2017) show that much of the decade-to-decade movement in
historical embeddings is sampling noise rather than real change. So instead of copying only the
latest embedding, we forecast with a weighted average of all past embeddings that favors recent decades.

This is **simple exponential smoothing** (Brown, 1956; Hyndman & Athanasopoulos, 2021, ch. 8), applied
to each of the 300 dimensions with one shared smoothing weight $\alpha \in (0, 1]$:

$$\mathbf{s}_{w,1800} = \mathbf{v}_{w,1800}, \qquad \mathbf{s}_{w,t} = \alpha\,\mathbf{v}_{w,t} + (1-\alpha)\,\mathbf{s}_{w,t-1}$$

$$\hat{\mathbf{v}}_{w,t} = \frac{\mathbf{s}_{w,t-1}}{\lVert\mathbf{s}_{w,t-1}\rVert}$$

Unrolled, the forecast weights the embedding from *k* decades ago by $\alpha(1-\alpha)^{k-1}$, so weights shrink
geometrically with age. The forecast is rescaled to unit length because every HistWords vector has
unit length. This keeps MSE honest: a shorter vector would lower MSE without pointing in a better
direction (see `scoring.md`). Setting $\alpha = 1$ gives exactly the copy-previous simple baseline,
so this model contains the simple baseline as a special case.

**Selecting $\alpha$.** The only parameter is $\alpha$, chosen from {0.05, 0.10, ..., 1.00} by mean cosine
similarity on the dev decade (forecasting 1960 from 1800-1950). Nothing else is fit. We also log each
$\alpha$'s cosine on the training decades (1810-1950) as a check that the choice is not a one-decade fluke.

**Testing.** With $\alpha$ frozen, we forecast 1970 from 1800-1960, 1980 from 1800-1970, and 1990 from
1800-1980. Each forecast uses only decades before its target.

**Why we chose it.** Before writing this baseline we compared several ways of averaging past embeddings,
using dev and the training decades 1900-1950 only (not test):
- means of the last 2, 3, 5 or 8 decades;
- the mean of all history;
- exponential smoothing;
- a least-squares fit of 8 free lag weights.

All of the recent-history averages beat copying. Exponential smoothing at $\alpha = 0.3$ was best on dev
(0.6873 under the unrolled form used in that comparison). The 8 free weights fit on training data matched
it (0.6874) and came out roughly geometric (1, 0.52, 0.34, 0.23, 0.17, ...). In other words, the data
recover exponential decay on their own, so the one-parameter model gives up nothing.

## How to run

From the `Milestone 2/` folder, after preparing the data (see `scoring.md`):

```bash
python strong-baseline.py --embeddings data/embeddings.npz --out-dir output
python score.py --gold data/dev_gold.npz  --pred output/strong_dev.npz
python score.py --gold data/test_gold.npz --pred output/strong_test.npz
```

It runs in under 20 seconds on a laptop CPU, with no GPU or training. Outputs:
`output/strong_dev.npz` and `output/strong_test.npz` (predictions in `score.py` format), and
`output/strong_search.json` (train and dev cosine for every $\alpha$).

## Selected model

$\alpha = 0.30$ (dev cosine 0.6874). The most recent decade gets weight 0.30, the one before 0.21, then 0.147,
and so on. Dev cosine is flat near the optimum (0.6855 to 0.6874 for $\alpha$ from 0.25 to 0.35). The training
decades peak at a similar value ($\alpha = 0.35$, train cosine 0.7088), so the choice is stable. Cosine falls
steadily toward $\alpha = 1$ (copy: dev 0.6195), and also for very small $\alpha$, which over-weights the distant past.

## Results

| System | Split | cos | MSE | Spearman (change) |
|---|---|---:|---:|---:|
| Copy previous (simple) | dev (1960) | 0.6195 | 0.002537 | undefined |
| **Exponential smoothing** | dev (1960) | **0.6874** | **0.002084** | **0.9354** |
| Copy previous (simple) | test (all) | 0.5929 | 0.002714 | undefined |
| **Exponential smoothing** | test (all) | **0.6532** | **0.002312** | **0.9295** |
| LSTM encoder-decoder (`lstm-baseline.md`) | test (all) | 0.5688 | 0.002245 | 0.7121 |

Per test decade:

| Target | Copy cos | Smoothing cos | Gain |
|---|---:|---:|---:|
| 1970 | 0.6068 | 0.6679 | +0.061 |
| 1980 | 0.5903 | 0.6490 | +0.059 |
| 1990 | 0.5817 | 0.6425 | +0.061 |

Scorer output on test:

```
target      rows      cos        MSE   Spearman
1970      12,599   0.6679   0.002214     0.9312
1980      12,599   0.6490   0.002340     0.9299
1990      12,599   0.6425   0.002383     0.9341
all       37,797   0.6532   0.002312     0.9295
```

## Discussion

Smoothing beats the simple baseline by about +0.06 cosine in every test decade, matching the gain seen on
dev and the training decades. That supports the noise explanation: an average of several noisy snapshots
locates a word's meaning better than the latest snapshot alone.

The LSTM reports slightly lower MSE (0.002245) than smoothing (0.002312), but only because it outputs vectors
about half the length of the real ones. Rescaled to unit length, its MSE is 0.002875, worse than both baselines.

The Spearman correlation of 0.93 needs care. A word's predicted change is how far its smoothed history sits from its latest
embedding. That distance is large for words whose embeddings are unstable from decade to decade, and those same words
tend to show large measured change again. So much of this ranking ability likely reflects stable per-word noise, such
as word frequency, rather than anticipating new meanings (Dubossarsky et al., 2017). Separating the two, for example
by checking errors by frequency band, is a natural next step. Any extension must beat this baseline, not just the copy baseline.

## References

- Brown, R. G. (1956). *Exponential Smoothing for Predicting Demand*. Arthur D. Little Inc.
- Dubossarsky, H., Grossman, E., & Weinshall, D. (2017). Outta control: Laws of semantic change and inherent biases in word representation models. *EMNLP*.
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.), chapter 8: Exponential smoothing. OTexts. https://otexts.com/fpp3/
