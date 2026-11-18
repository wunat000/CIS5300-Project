# Additional baseline: LSTM encoder-decoder (Tsakalidis & Liakata, 2020)

This was our first strong-baseline attempt. It did not beat the copy-previous baseline on cosine
similarity, so we replaced it with exponential smoothing (`strong-baseline.md`) and keep it here as
a published-model comparison.

## Method

We adapt the future-prediction model (seq2seq_f) of Tsakalidis and Liakata (2020), who forecast
word embeddings over time and treat words with large forecast errors as semantically shifted. Their
model forecasts several future time steps from a fixed prefix. We use it to predict **one** future
300-dimensional embedding from a word's whole history:

$$\hat{\mathbf{v}}_{w,t} = f_\theta(\mathbf{v}_{w,1800}, \dots, \mathbf{v}_{w,t-10})$$

**Architecture** (their Section 3.1-3.2):

- Encoder: two stacked LSTM layers with dropout on their outputs. The second layer's final output is the encoded state.
- Decoder: the encoded state is fed as the input of a second two-layer LSTM (one step, since we forecast one decade). A dense layer maps its output to 300 dimensions.

**Training.** One model is trained across all 12,599 words on target decades 1810 to 1950: 1800 predicts 1810, 1800-1810
predicts 1820, and so on up to 1800-1940 predicting 1950. That gives 15 training targets per word. Loss is the mean squared
error between predicted and actual embeddings, optimized with Adam (learning rate 0.001), as in the paper. Because the
encoder only reads forward in time, its output after decade *s* encodes exactly the prefix up to *s*. So one pass over a
word's 1800-1940 sequence produces all 15 forecasts. We verified this gives the same outputs as feeding each prefix separately.

**Model selection.** Tsakalidis and Liakata ran 25 hyperparameter trials over the grid in their Appendix A and chose by
mean cosine similarity on held-out data. We draw 25 random configurations from the same grid:

| Hyperparameter | Values |
|---|---|
| encoder LSTM 1 / 2 units | {32, 64, 128, 256, 512} / {32, 64} |
| decoder LSTM 1 / 2 units | {32, 64} / {32, 64, 128, 256, 512} |
| dropout | {0.1, 0.25, 0.5} |
| batch size (words) | {32, 64, 128, 256, 512, 1024} |
| epochs | {10, 20, 30, 40, 50} |

They used hyperopt's Tree of Parzen Estimators to choose trials; we use random search to avoid an extra dependency.
Each trial trains for 50 epochs and is evaluated on dev after epochs 10, 20, 30, 40 and 50. This is equivalent to
treating the epoch count as a hyperparameter. The dev set is predicting 1960 from 1800-1950, and it is used only for
this selection.

**Testing.** The selected model is frozen. It predicts 1970 from the actual embeddings of 1800-1960, 1980 from
1800-1970, and 1990 from 1800-1980. Each forecast sees only decades before its target.

## How to run

From the `Milestone 2/` folder, after preparing the data (see `scoring.md`):

```bash
python lstm-baseline.py --embeddings data/embeddings.npz --out-dir output --trials 25 --device auto --seed 0
python score.py --gold data/dev_gold.npz  --pred output/lstm_dev.npz
python score.py --gold data/test_gold.npz --pred output/lstm_test.npz
```

`--device auto` uses CUDA if available, then Apple MPS, then CPU. The full search took about 26 minutes on an
Apple Silicon laptop (MPS). Trials took 15 to 125 seconds, depending mostly on batch size. Outputs:

- `output/lstm_dev.npz`, `output/lstm_test.npz`: predictions in `score.py` format
- `output/lstm_model.pt`: selected weights and hyperparameters
- `output/lstm_search.json`: every trial's settings and dev scores at each epoch checkpoint
- `output/lstm_train.log`: the training log

Runs are seeded, but GPU (MPS/CUDA) kernels are not guaranteed to be bitwise deterministic, so a rerun may
differ slightly.

## Selected model

Trial 22 had the best dev cosine (0.6059): encoder 512 then 32 units, decoder 64 then 512 units, dropout 0.1,
batch size 128, 50 epochs. Dev cosine across the 25 trials ranged from 0.376 to 0.606. The best trials all used
low dropout (0.1): the six best trials all did. With dropout 0.5, no trial exceeded 0.475.

**Every trial was still improving at epoch 50**, the largest value in the paper's grid. In all 25 trials, dev
cosine rose at every checkpoint. The selected trial went
from dev cosine 0.546 at 10 epochs to 0.585, 0.597, 0.603 and 0.606 at 50. So these models are under-trained
under the paper's budget.

## Results

| System | Split | cos | MSE | Spearman (change) |
|---|---|---:|---:|---:|
| Copy previous (simple) | dev (1960) | **0.6195** | 0.002537 | undefined |
| LSTM encoder-decoder | dev (1960) | 0.6059 | **0.002113** | **0.7104** |
| Copy previous (simple) | test (all) | **0.5929** | 0.002714 | undefined |
| LSTM encoder-decoder | test (all) | 0.5688 | **0.002245** | **0.7121** |

Per test decade (LSTM): 1970 cos 0.5861, 1980 cos 0.5663, 1990 cos 0.5540; Spearman 0.7018, 0.7108, 0.7292.

Scorer output on test:

```
target      rows      cos        MSE   Spearman
1970      12,599   0.5861   0.002183     0.7018
1980      12,599   0.5663   0.002253     0.7108
1990      12,599   0.5540   0.002298     0.7292
all       37,797   0.5688   0.002245     0.7121
```

## Discussion

**The LSTM does not beat the copy baseline on the headline metric.** Its forecasts point in a less accurate direction
than the previous decade's embedding: test cosine 0.569 vs 0.593.

**Its lower MSE comes from shrinkage, not better direction.** The gold embeddings have unit length, but the LSTM
predicts vectors with median length 0.51 (5th-95th percentile 0.37-0.64). Under squared error, pulling an uncertain
forecast toward the origin lowers the loss. After rescaling its forecasts to unit length, its test MSE is 0.002875,
worse than the copy baseline's 0.002714. This is the divergence between MSE and cosine described in `scoring.md`, and
the reason cosine is our headline metric.

**It does learn which words will change.** The copy baseline cannot rank words by future change because it predicts
none. The LSTM's implied change $1 - \cos(\hat{\mathbf{v}}_{w,t}, \mathbf{v}_{w,t-1})$ has Spearman 0.71 with the actual
change on test, and this holds steady across 1970, 1980 and 1990. Milestone 1 found that change scores are dominated by a
stable per-word level, which reflects vector noise as well as real change (Dubossarsky et al., 2017). So part of this
signal may be learning which words are unstable rather than anticipating meaning change.

**Why the model struggles.** The paper's architecture was designed for anomaly detection, where forecasts should be
imperfect for shifted words. Its encoder squeezes a 300-dimensional history through a 32- or 64-unit bottleneck, which
makes reproducing a specific word's position in embedding space hard, even though copying the input would already score
0.59. Possible extensions for Milestone 3:

- a residual decoder that predicts the change from the last embedding instead of the embedding itself;
- a cosine training loss or unit-length outputs to remove the shrinkage incentive;
- training longer than 50 epochs;
- adding frequency features from Hamilton et al. (2016).

## References

- Dubossarsky, H., Grossman, E., & Weinshall, D. (2017). Outta control: Laws of semantic change and inherent biases in word representation models. *EMNLP*.
- Hamilton, W. L., Leskovec, J., & Jurafsky, D. (2016). Diachronic word embeddings reveal statistical laws of semantic change. *ACL*.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735-1780.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
- Tsakalidis, A., & Liakata, M. (2020). Sequential modelling of the evolution of word representations for semantic change detection. *EMNLP*. (arXiv:2004.13703)
