#' Compare query strategies on labelled data
#'
#' Simulates active learning on data whose labels are known. The labels are
#' hidden and revealed only when a strategy asks for them. In every
#' repetition the data are split into a test set and a pool, and all strategies
#' start from the same split and the same initial labels, so their results can
#' be compared in pairs.
#'
#' Set a seed with [set.seed()] for reproducible results.
#'
#' @param x Predictors, a data frame or a matrix.
#' @param y Classes, one per row of `x`, without missing values.
#' @param model An [al_model()].
#' @param strategies A named list of [query strategies][query_strategies].
#'   Unnamed elements get the name of the strategy.
#' @param n_init Number of labels at the start.
#' @param batch Number of labels per round.
#' @param budget Total number of labels, including the initial ones.
#' @param reps Number of repetitions.
#' @param test Share of the observations used as test set. The split is made
#'   within each class.
#' @param init `"random"`: the initial labels are a random sample of the pool,
#'   as in practice. A rare class may then be missing at first.
#'   `"stratified"`: one random observation of each class, the rest random.
#' @param metrics Names of [al_metrics()], or a named list of functions
#'   `function(truth, pred, probs)`.
#' @param stop Optional [stopping rule][stop_rules]. The simulation always
#'   runs until the budget is used, but the column `stopped` shows from which
#'   round on the rule would have ended the labelling.
#'
#' @return A data frame of class `al_curves` with one row per strategy,
#'   repetition and round: `strategy`, `rep`, `round`, `n_labeled`, one column
#'   per metric (on the test set), `n_<class>` (labels found per class) and,
#'   with `stop`, `stopped`.
#' @seealso [summary.al_curves()] and [plot.al_curves()] for the results,
#'   [al_area()]
#' @examples
#' set.seed(1)
#' res <- al_simulate(
#'   iris[, 1:4], iris$Species, model_nb(),
#'   strategies = list(query_random(), query_margin()),
#'   n_init = 6, batch = 4, budget = 30, reps = 3
#' )
#' summary(res)
#' plot(res, "accuracy")
#' @export
al_simulate <- function(x, y, model,
                        strategies = list(query_random(), query_margin()),
                        n_init = 10L, batch = 10L, budget = 100L, reps = 10L,
                        test = 0.3, init = c("random", "stratified"),
                        metrics = c("accuracy", "balanced_accuracy",
                                    "macro_f1"),
                        stop = NULL) {
  init <- match.arg(init)
  x <- al_check_x(x)
  if (length(y) != nrow(x) || anyNA(y)) {
    stop("`y` must contain one class per row of `x`, without missing values.",
         call. = FALSE)
  }
  y <- if (is.factor(y)) droplevels(y) else factor(as.character(y))
  if (nlevels(y) < 2L) {
    stop("`y` must have at least two classes.", call. = FALSE)
  }
  strategies <- al_check_strategies(strategies)
  metrics <- al_check_metrics(metrics)
  rules <- if (is.null(stop)) NULL else al_check_rules(stop)
  for (a in c("n_init", "batch", "budget", "reps")) {
    v <- get(a)
    if (!is.numeric(v) || length(v) != 1L || !is.finite(v) || v < 1) {
      stop(sprintf("`%s` must be a single number >= 1.", a), call. = FALSE)
    }
  }
  if (!is.numeric(test) || length(test) != 1L || is.na(test) || test <= 0 ||
      test >= 1) {
    stop("`test` must be a single number in (0, 1).", call. = FALSE)
  }
  if (init == "stratified" && n_init < nlevels(y)) {
    stop("`n_init` must be at least the number of classes for ",
         "init = \"stratified\".", call. = FALSE)
  }
  if (budget < n_init) {
    stop("`budget` must not be smaller than `n_init`.", call. = FALSE)
  }
  groups <- split(seq_along(y), y)
  if (any(lengths(groups) < 2L)) {
    stop("Every class needs at least two observations.", call. = FALSE)
  }

  out <- list()
  for (r in seq_len(reps)) {
    te <- unlist(lapply(groups, function(g) {
      k <- min(max(round(test * length(g)), 1), length(g) - 1)
      g[sample.int(length(g), k)]
    }), use.names = FALSE)
    pool <- setdiff(seq_along(y), te)
    if (length(pool) < budget) {
      stop(sprintf("The pool has only %d observations, fewer than `budget`.",
                   length(pool)), call. = FALSE)
    }
    first <- al_initial(y[pool], n_init, init)
    for (s in names(strategies)) {
      out[[length(out) + 1L]] <- data.frame(
        strategy = s, rep = r,
        al_run(x[pool, , drop = FALSE], y[pool], x[te, , drop = FALSE], y[te],
               model, strategies[[s]], first, batch, budget, metrics, rules),
        check.names = FALSE
      )
    }
  }
  out <- do.call(rbind, out)
  out$strategy <- factor(out$strategy, levels = names(strategies))
  attr(out, "metrics") <- names(metrics)
  class(out) <- c("al_curves", "data.frame")
  out
}

al_initial <- function(y, n, init) {
  if (init == "random") {
    return(sample.int(length(y), n))
  }
  one <- vapply(split(seq_along(y), y), function(g) g[sample.int(length(g), 1L)],
                integer(1))
  rest <- setdiff(seq_along(y), one)
  c(unname(one), rest[sample.int(length(rest), n - length(one))])
}

# One active learning run.
al_run <- function(x, y, x_test, y_test, model, strategy, first, batch, budget,
                   metrics, rules) {
  known <- y
  known[-first] <- NA
  s <- al_start(x, known, model)
  perf <- list()
  stopped <- logical()
  repeat {
    p <- predict(s, x_test, type = "prob")
    pred <- al_class(p)
    perf[[length(perf) + 1L]] <- vapply(metrics, function(f) {
      as.numeric(f(y_test, pred, p))
    }, numeric(1))
    if (!is.null(rules)) {
      stopped <- c(stopped, any(stopped) || al_should_stop(s, rules))
    }
    left <- budget - sum(!is.na(s$y))
    if (left <= 0) break
    rows <- al_query(s, strategy, n = min(batch, left))
    s <- al_update(s, rows, y[rows])
  }
  h <- s$history
  out <- data.frame(h[c("round", "n_labeled")], do.call(rbind, perf),
                    h[startsWith(names(h), "n_") & names(h) != "n_labeled"],
                    check.names = FALSE)
  if (!is.null(rules)) out$stopped <- stopped
  out
}

al_check_strategies <- function(strategies) {
  if (inherits(strategies, "al_strategy")) {
    strategies <- list(strategies)
  }
  if (!is.list(strategies) || !length(strategies) ||
      !all(vapply(strategies, inherits, logical(1), what = "al_strategy"))) {
    stop("`strategies` must be a list of query_*() strategies.", call. = FALSE)
  }
  nm <- names(strategies)
  if (is.null(nm)) nm <- rep("", length(strategies))
  own <- vapply(strategies, function(s) s$name, character(1))
  nm[nm == ""] <- own[nm == ""]
  if (anyDuplicated(nm)) {
    stop("The strategies need different names: ",
         paste(unique(nm[duplicated(nm)]), collapse = ", "),
         " occurs more than once. Use a named list.", call. = FALSE)
  }
  names(strategies) <- nm
  strategies
}

#' Built-in metrics
#'
#' The metrics available by name in [al_simulate()] and [stop_metric()].
#' Higher is better for all of them.
#'
#' * `accuracy`: share of correct predictions.
#' * `balanced_accuracy`: average recall of the classes that occur in `truth`.
#' * `macro_f1`: average F1 score of the classes that occur in `truth` or
#'   among the predictions.
#' * `min_recall`: recall of the worst class.
#'
#' @return A named list of functions `function(truth, pred, probs)`.
#' @examples
#' names(al_metrics())
#' truth <- factor(c("a", "a", "b"))
#' pred <- factor(c("a", "b", "b"))
#' al_metrics()$balanced_accuracy(truth, pred, NULL)
#' @export
al_metrics <- function() {
  recall <- function(truth, pred) {
    n <- tabulate(truth, nlevels(truth))
    hit <- tabulate(truth[truth == pred], nlevels(truth))
    (hit / n)[n > 0]
  }
  list(
    accuracy = function(truth, pred, probs) mean(truth == pred),
    balanced_accuracy = function(truth, pred, probs) mean(recall(truth, pred)),
    macro_f1 = function(truth, pred, probs) {
      K <- nlevels(truth)
      n <- tabulate(truth, K) + tabulate(pred, K)
      hit <- tabulate(truth[truth == pred], K)
      mean((2 * hit / n)[n > 0])
    },
    min_recall = function(truth, pred, probs) min(recall(truth, pred))
  )
}

al_check_metrics <- function(metrics) {
  if (is.function(metrics)) {
    metrics <- list(custom = metrics)
  }
  if (is.character(metrics) && length(metrics)) {
    bad <- setdiff(metrics, names(al_metrics()))
    if (length(bad)) {
      stop("Unknown metric(s): ", paste(bad, collapse = ", "),
           ". Available: ", paste(names(al_metrics()), collapse = ", "), ".",
           call. = FALSE)
    }
    return(al_metrics()[metrics])
  }
  if (!is.list(metrics) || !length(metrics) || is.null(names(metrics)) ||
      any(names(metrics) == "") || anyDuplicated(names(metrics)) ||
      !all(vapply(metrics, is.function, logical(1)))) {
    stop("Metrics must be names of al_metrics() or a named list of functions.",
         call. = FALSE)
  }
  metrics
}

al_check_curve_metric <- function(curves, metric) {
  if (!inherits(curves, "al_curves")) {
    stop("Curves must come from al_simulate().", call. = FALSE)
  }
  ok <- setdiff(names(curves), c("strategy", "rep", "round", "n_labeled",
                                 "stopped"))
  if (!is.character(metric) || length(metric) != 1L || !metric %in% ok) {
    stop("`metric` must be one of: ", paste(ok, collapse = ", "), ".",
         call. = FALSE)
  }
}

#' Area under the learning curve
#'
#' Summarises each learning curve by its area (trapezoidal rule), divided by
#' the range of the number of labels. The result is the average value of the
#' metric over the labelling process, on the scale of the metric.
#'
#' @param curves Result of [al_simulate()].
#' @param metric Name of a metric column, or of a column `n_<class>`.
#'
#' @return A data frame with the columns `strategy`, `rep` and `area`.
#'   Repetitions are paired across strategies.
#' @examples
#' set.seed(1)
#' res <- al_simulate(iris[, 1:4], iris$Species, model_nb(), n_init = 6,
#'                    batch = 4, budget = 30, reps = 3)
#' al_area(res, "accuracy")
#' @export
al_area <- function(curves, metric = "balanced_accuracy") {
  al_check_curve_metric(curves, metric)
  key <- unique(data.frame(strategy = curves$strategy, rep = curves$rep))
  key$area <- vapply(seq_len(nrow(key)), function(i) {
    j <- curves$strategy == key$strategy[i] & curves$rep == key$rep[i]
    n <- curves$n_labeled[j]
    v <- curves[[metric]][j]
    if (length(n) < 2L) {
      return(v)
    }
    sum(diff(n) * (v[-1L] + v[-length(v)]) / 2) / (max(n) - min(n))
  }, numeric(1))
  key <- key[order(key$strategy, key$rep), ]
  rownames(key) <- NULL
  key
}

#' Summarise and plot learning curves
#'
#' `summary()` averages the results of [al_simulate()] over the repetitions.
#' `plot()` draws the average learning curve of each strategy.
#'
#' @param object,x Result of [al_simulate()].
#' @param metric Name of the metric to summarise or plot. For the plot also a
#'   column `n_<class>`, which shows how quickly a class is found. By default
#'   the first metric of the simulation is plotted and all are summarised.
#' @param ... For `plot()`: further arguments passed to [graphics::matplot()].
#' @return `plot()` returns `x` invisibly. `summary()` returns a data frame with one row per strategy and
#'   metric: mean and standard deviation over the repetitions of the area under
#'   the learning curve ([al_area()]) and of the final value.
#' @examples
#' set.seed(1)
#' res <- al_simulate(iris[, 1:4], iris$Species, model_nb(), n_init = 6,
#'                    batch = 4, budget = 30, reps = 3)
#' summary(res, "accuracy")
#' plot(res, "accuracy")
#' @export
summary.al_curves <- function(object, metric = attr(object, "metrics"), ...) {
  last <- object$n_labeled == max(object$n_labeled)
  do.call(rbind, lapply(metric, function(m) {
    a <- al_area(object, m)
    lv <- levels(object$strategy)
    by <- function(v, g, f) {
      unname(vapply(split(v, g), f, numeric(1))[lv])
    }
    data.frame(
      metric = m, strategy = lv,
      area_mean = by(a$area, a$strategy, mean),
      area_sd = by(a$area, a$strategy, stats::sd),
      final_mean = by(object[[m]][last], object$strategy[last], mean),
      final_sd = by(object[[m]][last], object$strategy[last], stats::sd)
    )
  }))
}

#' @rdname summary.al_curves
#' @export
plot.al_curves <- function(x, metric = attr(x, "metrics")[1L], ...) {
  al_check_curve_metric(x, metric)
  m <- tapply(x[[metric]], list(x$n_labeled, x$strategy), mean)
  k <- ncol(m)
  col <- rep_len(grDevices::palette.colors(9L, "Okabe-Ito"), k)
  args <- list(x = as.numeric(rownames(m)), y = m, type = "l",
               lty = rep_len(1:3, k), lwd = 2, col = col,
               xlab = "Labelled observations", ylab = metric)
  dots <- list(...)
  args[names(dots)] <- dots
  do.call(graphics::matplot, args)
  graphics::legend(if (startsWith(metric, "n_")) "topleft" else "bottomright",
                   legend = colnames(m), col = args$col, lty = args$lty,
                   lwd = args$lwd, bty = "n", cex = 0.8)
  invisible(x)
}
