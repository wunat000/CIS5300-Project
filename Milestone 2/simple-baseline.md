# Simple baseline: copy the previous decade

## Method

The simplest forecast is that a word's embedding does not change. For target decade *t* we predict
the word's actual embedding from the decade before:

$$\hat{\mathbf{v}}_{w,t} = \mathbf{v}_{w,t-1}$$

The baseline needs no training. It is the embedding analogue of a majority-class baseline, and it is
the "persistence" forecast used as a reference in time-series evaluation. Its cosine similarity to the
truth is exactly $1 - \Delta_{w,t}$, where $\Delta_{w,t}$ is the decade-to-decade semantic change that
Milestone 1 computed. So the baseline scores well for stable words and badly for words that moved.
It predicts zero change for every word, so the Spearman correlation of predicted change is undefined.

## How to run

From the `Milestone 2/` folder, after preparing the data (see `scoring.md`):

```bash
python simple-baseline.py --embeddings data/embeddings.npz --split dev  --out output/simple_dev.npz
python simple-baseline.py --embeddings data/embeddings.npz --split test --out output/simple_test.npz
python score.py --gold data/test_gold.npz --pred output/simple_test.npz
```

## Sample output

The prediction file holds one 300-dimensional vector per (word, target decade); `output/simple_test.npz`
has `vectors` of shape (37797, 300). Its first rows, showing the first 4 dimensions (each is that word's
actual 1960 vector, used as the 1970 forecast):

```
word    target  vector[:4]
a       1970    [0.1447 0.134  0.0422 0.0655]
aaron   1970    [ 0.0823  0.0447  0.0098 -0.0472]
ab      1970    [0.0758 0.0749 0.078  0.0008]
```

To print these rows yourself:

```bash
python -c "import numpy as np; p = np.load('output/simple_test.npz'); print(p['words'][:3], p['years'][:3], p['vectors'][:3, :4])"
```

## Results

| Split | Target | cos | MSE | Spearman |
|---|---|---:|---:|---:|
| Dev | 1960 | 0.6195 | 0.002537 | undefined |
| Test | 1970 | 0.6068 | 0.002622 | undefined |
| Test | 1980 | 0.5903 | 0.002731 | undefined |
| Test | 1990 | 0.5817 | 0.002789 | undefined |
| Test | all | **0.5929** | **0.002714** | undefined |

Scorer output on test:

```
target      rows      cos        MSE   Spearman
1970      12,599   0.6068   0.002622  undefined
1980      12,599   0.5903   0.002731  undefined
1990      12,599   0.5817   0.002789  undefined
all       37,797   0.5929   0.002714  undefined
```

A word's embedding keeps a cosine similarity of about 0.59 to the next decade's embedding on average.
That is far from 1, so even consecutive decades differ substantially, partly through real change and
partly through training noise in the embeddings (Dubossarsky et al., 2017). Similarity falls slightly
for later test decades, matching the upward drift in measured change after 1900 noted in Milestone 1.

## References

- Dubossarsky, H., Grossman, E., & Weinshall, D. (2017). Outta control: Laws of semantic change and inherent biases in word representation models. *EMNLP*.
