#' Query strategies
#'
#' A query strategy decides which unlabelled observations should be labelled
#' next. Pass it to [al_query()] or [al_simulate()].
#'
#' **Uncertainty.** Choose the observations the current model is least sure
#' about (Lewis and Gale, 1994):
#' * `query_lc()`: least confidence, `1 - max(p)`.
#' * `query_margin()`: small difference between the two largest
#'   probabilities, `1 - (p1 - p2)`.
#' * `query_entropy()`: Shannon entropy of the class probabilities.
#'
#' **Disagreement.** `query_committee()` trains several models and chooses the
#' observations on which they disagree (Seung et al., 1992). By default the
#' members are the session's model trained on bootstrap samples of the
#' labelled data, drawn within each class. Disagreement is the entropy of the
#' votes or the mean Kullback-Leibler divergence of the members from their
#' average.
#'
#' **Representativeness.** These strategies use distances between
#' observations. Factors are converted to dummy variables and all columns are
#' standardised.
#' * `query_coreset()`: greedy k-center selection (Sener and Savarese, 2018).
#'   Repeatedly takes the observation farthest from everything labelled or
#'   chosen so far. Needs no model, so it can choose the very first batch.
#' * `query_density()`: information density (Settles and Craven, 2008). The
#'   score of `base` is multiplied by the average similarity to the unlabelled
#'   data, raised to the power `beta`, which avoids outliers. The similarity
#'   is `1 / (1 + d)` with the Euclidean distance `d`.
#'
#' **Class imbalance.** `query_balanced()` follows the class-balanced active
#' learning of Bengar et al. (2022). It prefers informative observations whose
#' predicted classes fill the gap to equal class counts. With `n_k` labels in
#' class `k`, `L` labels in total, batch size `n` and `K` classes, class `k`
#' still needs `max((L + n) / K - n_k, 0)` labels. Observations are added one
#' at a time, each time minimising `-u + lambda * d`, where `u` is the score
#' of `base` rescaled to `[0, 1]` and `d` is the sum of absolute differences
#' between the needed labels and the expected labels of the batch, the sum of
#' its class probabilities. The original method solves a binary program
#' instead; the greedy version needs no solver. A class can only be favoured
#' once the model knows it, so the first labels should contain every class if
#' possible. The strategy aims at balanced labels; whether this also improves
#' the classifier depends on the data and the model, see [al_simulate()].
#'
#' **Other.** `query_random()` is the baseline every strategy should beat.
#' `query_custom()` turns your own score into a strategy.
#'
#' Ties are broken at random. Apart from `query_coreset()` and
#' `query_balanced()` the strategies choose the observations with the highest
#' scores, so a large batch may contain similar observations.
#'
#' @param size Number of bootstrap members.
#' @param measure `"vote_entropy"` or `"kl"`.
#' @param models Optional list of [al_model()] objects. If given, these are
#'   trained on all labelled data and used as the committee.
#' @param base A strategy that is based on a score: one of the uncertainty
#'   strategies, `query_committee()`, `query_density()` or `query_custom()`.
#' @param beta Weight of the density, a non-negative number.
#' @param lambda Weight of the class balance, a non-negative number. With 0
#'   only the score of `base` counts.
#' @param fun A function `function(state)` that returns one number per
#'   unlabelled observation, higher for observations that should be labelled
#'   first. `state` is a list with `x_pool` and `probs` (predictors and class
#'   probabilities of the unlabelled observations), `x_labeled`, `y_labeled`,
#'   `classes`, `model` (the [al_model()]) and `fitted` (what its `fit`
#'   function returned).
#' @param name A short label, used in printed output and plots.
#'
#' @return An object of class `al_strategy`.
#' @references
#' Bengar JZ, van de Weijer J, Lopez Fuentes L, Raducanu B (2022).
#' Class-balanced active learning for image classification. *WACV 2022*.
#' \doi{10.48550/arXiv.2110.04543}
#'
#' Lewis DD, Gale WA (1994). A sequential algorithm for training text
#' classifiers. *SIGIR '94*, 3-12. \doi{10.1007/978-1-4471-2099-5_1}
#'
#' Sener O, Savarese S (2018). Active learning for convolutional neural
#' networks: A core-set approach. *ICLR 2018*.
#' \doi{10.48550/arXiv.1708.00489}
#'
#' Settles B, Craven M (2008). An analysis of active learning strategies for
#' sequence labeling tasks. *EMNLP 2008*, 1070-1079.
#'
#' Seung HS, Opper M, Sompolinsky H (1992). Query by committee. *COLT '92*,
#' 287-294. \doi{10.1145/130385.130417}
#' @examples
#' query_margin()
#' query_committee(size = 10, measure = "kl")
#' query_balanced(query_entropy(), lambda = 1)
#'
#' # Own score: probability of one class of interest
#' query_custom(function(state) state$probs[, "virginica"], name = "virginica")
#' @name query_strategies
NULL

# score:  function(state) -> one number per pool row (or NULL)
# select: function(state, n) -> n distinct positions in the pool
al_strategy <- function(name, score = NULL, select = NULL,
                        needs_model = TRUE) {
  if (is.null(select)) {
    select <- function(state, n) al_top(al_score(state, score, name), n)
  }
  structure(list(name = name, score = score, select = select,
                 needs_model = needs_model), class = "al_strategy")
}

#' @export
print.al_strategy <- function(x, ...) {
  cat("<al_strategy> ", x$name, "\n", sep = "")
  invisible(x)
}

al_score <- function(state, score, name) {
  s <- score(state)
  if (!is.numeric(s) || length(s) != nrow(state$probs) || anyNA(s)) {
    stop(sprintf("Strategy '%s' must return one number per unlabelled observation (%d), without missing values.",
                 name, nrow(state$probs)), call. = FALSE)
  }
  as.numeric(s)
}

# Positions of the n largest values, ties broken at random.
al_top <- function(s, n) {
  order(-s, stats::runif(length(s)))[seq_len(n)]
}

# Rows sorted so that column 1 holds the largest probability.
al_top2 <- function(p) {
  i <- seq_len(nrow(p))
  j <- max.col(p, ties.method = "first")
  p1 <- p[cbind(i, j)]
  p[cbind(i, j)] <- -Inf
  list(p1 = p1, p2 = p[cbind(i, max.col(p, ties.method = "first"))])
}

al_plogp <- function(p) {
  ifelse(p > 0, p * log(p), 0)
}

#' @rdname query_strategies
#' @export
query_lc <- function() {
  al_strategy("least_confidence", function(state) {
    1 - al_top2(state$probs)$p1
  })
}

#' @rdname query_strategies
#' @export
query_margin <- function() {
  al_strategy("margin", function(state) {
    t2 <- al_top2(state$probs)
    1 - (t2$p1 - t2$p2)
  })
}

#' @rdname query_strategies
#' @export
query_entropy <- function() {
  al_strategy("entropy", function(state) -rowSums(al_plogp(state$probs)))
}

#' @rdname query_strategies
#' @export
query_random <- function() {
  al_strategy("random", select = function(state, n) {
    sample.int(nrow(state$x_pool), n)
  }, needs_model = FALSE)
}

#' @rdname query_strategies
#' @export
query_custom <- function(fun, name = "custom") {
  if (!is.function(fun)) {
    stop("`fun` must be a function.", call. = FALSE)
  }
  al_strategy(as.character(name)[1L], fun)
}

#' @rdname query_strategies
#' @export
query_committee <- function(size = 5L, measure = c("vote_entropy", "kl"),
                            models = NULL) {
  measure <- match.arg(measure)
  if (is.null(models)) {
    if (!is.numeric(size) || length(size) != 1L || !is.finite(size) ||
        size < 2) {
      stop("`size` must be a single number >= 2.", call. = FALSE)
    }
  } else if (!is.list(models) || length(models) < 2L ||
             !all(vapply(models, inherits, logical(1), what = "al_model"))) {
    stop("`models` must be a list of at least two al_model() objects.",
         call. = FALSE)
  }
  al_strategy(paste0("committee_", measure), function(state) {
    y <- state$y_labeled
    member <- function(model, i) {
      f <- al_fit(model, state$x_labeled[i, , drop = FALSE], y[i])
      al_probs(model, f, state$x_pool, state$classes)
    }
    ps <- if (is.null(models)) {
      groups <- split(seq_along(y), y, drop = TRUE)
      lapply(seq_len(size), function(b) {
        member(state$model, unlist(lapply(groups, function(g) {
          g[sample.int(length(g), replace = TRUE)]
        }), use.names = FALSE))
      })
    } else {
      lapply(models, member, i = seq_along(y))
    }
    m <- length(ps)
    if (measure == "vote_entropy") {
      votes <- Reduce(`+`, lapply(ps, function(p) {
        v <- array(0, dim(p))
        v[cbind(seq_len(nrow(p)), max.col(p, ties.method = "first"))] <- 1
        v
      })) / m
      -rowSums(al_plogp(votes))
    } else {
      # mean KL divergence from the average = entropy of the average minus
      # average entropy
      avg <- Reduce(`+`, ps) / m
      neg <- Reduce(`+`, lapply(ps, function(p) rowSums(al_plogp(p)))) / m
      pmax(neg - rowSums(al_plogp(avg)), 0)
    }
  })
}

# Numeric, standardised predictors of the labelled and unlabelled rows.
al_features <- function(state) {
  x <- rbind(state$x_labeled, state$x_pool)
  if (is.data.frame(x)) {
    x <- stats::model.matrix(~ ., stats::model.frame(~ ., x,
                                                     na.action = stats::na.pass))
    x <- x[, -1L, drop = FALSE]
  }
  if (!is.numeric(x) || anyNA(x)) {
    stop("Distance-based strategies need predictors without missing values ",
         "that can be converted to numbers.", call. = FALSE)
  }
  s <- apply(x, 2L, stats::sd)
  s[is.na(s) | s == 0] <- 1
  x <- sweep(sweep(x, 2L, colMeans(x)), 2L, s, `/`)
  n_lab <- nrow(state$x_labeled)
  list(labeled = x[seq_len(n_lab), , drop = FALSE],
       pool = x[n_lab + seq_len(nrow(state$x_pool)), , drop = FALSE])
}

# Squared Euclidean distances between the rows of a and the rows of b.
al_dist2 <- function(a, b) {
  pmax(outer(rowSums(a^2), rowSums(b^2), `+`) - 2 * tcrossprod(a, b), 0)
}

# Apply `f` to the squared distances from blocks of rows of `a` to `b`, which
# keeps the memory use low for large pools.
al_by_block <- function(a, b, f, block = 1000L) {
  idx <- split(seq_len(nrow(a)), (seq_len(nrow(a)) - 1L) %/% block)
  unlist(lapply(idx, function(i) f(al_dist2(a[i, , drop = FALSE], b))),
         use.names = FALSE)
}

#' @rdname query_strategies
#' @export
query_coreset <- function() {
  al_strategy("coreset", select = function(state, n) {
    f <- al_features(state)
    chosen <- integer(n)
    d <- if (nrow(f$labeled)) {
      al_by_block(f$pool, f$labeled, function(d2) {
        d2[cbind(seq_len(nrow(d2)), max.col(-d2, ties.method = "first"))]
      })
    } else {
      # nothing labelled: start with the observation closest to the centre
      -rowSums(f$pool^2)
    }
    start <- !nrow(f$labeled)
    for (j in seq_len(n)) {
      if (j > 1L) d[chosen[seq_len(j - 1L)]] <- -Inf
      chosen[j] <- al_top(d, 1L)
      new <- drop(al_dist2(f$pool, f$pool[chosen[j], , drop = FALSE]))
      d <- if (start && j == 1L) new else pmin(d, new)
    }
    chosen
  }, needs_model = FALSE)
}

al_check_base <- function(base) {
  if (!inherits(base, "al_strategy") || is.null(base$score)) {
    stop("`base` must be a strategy based on a score, for example ",
         "query_entropy().", call. = FALSE)
  }
}

al_check_weight <- function(x, arg) {
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x < 0) {
    stop(sprintf("`%s` must be a single non-negative number.", arg),
         call. = FALSE)
  }
}

#' @rdname query_strategies
#' @export
query_density <- function(base = query_entropy(), beta = 1) {
  al_check_base(base)
  al_check_weight(beta, "beta")
  al_strategy(paste0("density_", base$name), function(state) {
    pool <- al_features(state)$pool
    sim <- al_by_block(pool, pool, function(d2) rowMeans(1 / (1 + sqrt(d2))))
    al_score(state, base$score, base$name) * sim^beta
  })
}

#' @rdname query_strategies
#' @export
query_balanced <- function(base = query_entropy(), lambda = 1) {
  al_check_base(base)
  al_check_weight(lambda, "lambda")
  al_strategy(paste0("balanced_", base$name), select = function(state, n) {
    u <- al_score(state, base$score, base$name)
    r <- range(u)
    u <- if (r[2L] > r[1L]) (u - r[1L]) / (r[2L] - r[1L]) else u * 0
    K <- length(state$classes)
    have <- tabulate(state$y_labeled, K)
    gap <- pmax((sum(have) + n) / K - have, 0)
    tp <- t(state$probs)
    chosen <- integer(n)
    for (j in seq_len(n)) {
      value <- u - lambda * colSums(abs(gap - tp))
      if (j > 1L) value[chosen[seq_len(j - 1L)]] <- -Inf
      chosen[j] <- al_top(value, 1L)
      gap <- gap - tp[, chosen[j]]
    }
    chosen
  })
}
