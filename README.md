# activeLearnKit

Pool-based active learning for classification in R, with **any classifier that
returns class probabilities**. The model chooses which unlabelled observations
should be labelled next, so that fewer labels are needed.

> Status: early development (`0.0.0.9000`).

## What is in the package

| Part | Functions |
|---|---|
| Classifier | `al_model()` for your own, `model_nb()` built in |
| Uncertainty | `query_lc()`, `query_margin()`, `query_entropy()` |
| Disagreement | `query_committee()` (vote entropy or KL divergence) |
| Representativeness | `query_coreset()`, `query_density()` |
| Class imbalance | `query_balanced()`, after Bengar et al. (2022) |
| Baseline and own score | `query_random()`, `query_custom()` |
| Labelling loop | `al_start()`, `al_query()`, `al_update()`, `predict()` |
| Stopping rules | `stop_budget()`, `stop_stable()`, `stop_metric()`, `al_should_stop()` |
| Comparing strategies | `al_simulate()`, `al_area()`, `summary()`, `plot()` |

## Installation

```r
# install.packages("remotes")
remotes::install_local("path/to/activeLearnKit")
```

## Example

```r
library(activeLearnKit)

# y contains NA for unlabelled observations
s <- al_start(x, y, model_nb())

rows <- al_query(s, query_balanced(), n = 10)   # which rows to label next?
s <- al_update(s, rows, new_labels)             # add their labels, retrain
predict(s, new_x)

# Compare strategies on data that are already labelled
res <- al_simulate(x_known, y_known, model_nb(),
                   strategies = list(query_random(), query_margin(),
                                     query_balanced()))
summary(res)
plot(res, "balanced_accuracy")
```

## Related package

[selectivePredKit](https://github.com/fatihsaglam/selectivePredKit) decides
when a trained classifier should abstain. Both packages work with class
probabilities in the same format.

## License

MIT
