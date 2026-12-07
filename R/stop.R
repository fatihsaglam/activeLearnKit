#' Stopping rules
#'
#' Decide when enough observations have been labelled. Check a rule with
#' `al_should_stop()` after each [al_update()], or pass it to [al_simulate()]
#' to see when it would have stopped.
#'
#' * `stop_budget()`: stop when `n` observations have been labelled.
#' * `stop_stable()`: stop when the predictions hardly change any more
#'   (Bloodgood and Vijay-Shanker, 2009). After each round the predictions for
#'   all observations are compared with those of the previous round; the rule
#'   applies when Cohen's kappa was at least `kappa` in the last `rounds`
#'   comparisons. Needs no additional labels. With small batches predictions
#'   change little from round to round, so use more rounds.
#' * `stop_metric()`: stop when the model reaches a value of a metric on
#'   labelled validation data. These labels have to be paid for too and must
#'   not be part of the session.
#'
#' @param n Number of labelled observations.
#' @param kappa Smallest agreement that counts as stable.
#' @param rounds Number of consecutive stable rounds.
#' @param x,y Predictors and labels of the validation data.
#' @param value Value to reach.
#' @param metric Name of one of the [al_metrics()], or a function
#'   `function(truth, pred, probs)`. Higher must be better.
#' @param session An [al_session][al_start()].
#' @param rule A stopping rule or a list of them. With a list, learning stops
#'   as soon as one rule applies.
#'
#' @return The `stop_*()` functions return an object of class `al_stop`,
#'   `al_should_stop()` returns `TRUE` or `FALSE`.
#' @references
#' Bloodgood M, Vijay-Shanker K (2009). A method for stopping active learning
#' based on stabilizing predictions and the need for user-adjustable stopping.
#' *CoNLL-2009*, 39-47. \doi{10.48550/arXiv.1409.5165}
#' @examples
#' set.seed(1)
#' y <- iris$Species
#' y[-c(1, 51, 101)] <- NA
#' s <- al_start(iris[, 1:4], y, model_nb())
#' rules <- list(stop_budget(60), stop_stable(0.98, rounds = 3))
#' while (!al_should_stop(s, rules)) {
#'   rows <- al_query(s, query_margin(), n = 5)
#'   s <- al_update(s, rows, iris$Species[rows])
#' }
#' s$history
#' @name stop_rules
NULL

al_stop_rule <- function(name, check) {
  structure(list(name = name, check = check), class = "al_stop")
}

#' @export
print.al_stop <- function(x, ...) {
  cat("<al_stop> ", x$name, "\n", sep = "")
  invisible(x)
}

#' @rdname stop_rules
#' @export
stop_budget <- function(n) {
  if (!is.numeric(n) || length(n) != 1L || !is.finite(n) || n < 1) {
    stop("`n` must be a single number >= 1.", call. = FALSE)
  }
  al_stop_rule(sprintf("%s labels", format(n)), function(session) {
    sum(!is.na(session$y)) >= n
  })
}

#' @rdname stop_rules
#' @export
stop_stable <- function(kappa = 0.99, rounds = 3L) {
  if (!is.numeric(kappa) || length(kappa) != 1L || is.na(kappa) ||
      kappa <= 0 || kappa > 1) {
    stop("`kappa` must be a single number in (0, 1].", call. = FALSE)
  }
  if (!is.numeric(rounds) || length(rounds) != 1L || !is.finite(rounds) ||
      rounds < 1) {
    stop("`rounds` must be a single number >= 1.", call. = FALSE)
  }
  al_stop_rule(
    sprintf("kappa >= %s in %s round(s)", format(kappa), format(rounds)),
    function(session) {
      k <- session$history$kappa
      k <- k[!is.na(k)]
      length(k) >= rounds && all(utils::tail(k, rounds) >= kappa)
    }
  )
}

#' @rdname stop_rules
#' @export
stop_metric <- function(x, y, value, metric = "balanced_accuracy") {
  x <- al_check_x(x)
  if (length(y) != nrow(x) || anyNA(y)) {
    stop("`y` must contain one label per row of `x`, without missing values.",
         call. = FALSE)
  }
  if (!is.numeric(value) || length(value) != 1L || !is.finite(value)) {
    stop("`value` must be a single number.", call. = FALSE)
  }
  m <- al_check_metrics(metric)
  al_stop_rule(
    sprintf("%s >= %s on validation data", names(m), format(value)),
    function(session) {
      if (is.null(session$fitted)) {
        return(FALSE)
      }
      p <- predict(session, x, type = "prob")
      isTRUE(m[[1L]](al_as_label(y, session$classes), al_class(p), p) >= value)
    }
  )
}

#' @rdname stop_rules
#' @export
al_should_stop <- function(session, rule) {
  al_check_session(session)
  if (!anyNA(session$y)) {
    return(TRUE)
  }
  any(vapply(al_check_rules(rule), function(r) r$check(session), logical(1)))
}

al_check_rules <- function(rule) {
  if (inherits(rule, "al_stop")) {
    rule <- list(rule)
  }
  if (!is.list(rule) || !length(rule) ||
      !all(vapply(rule, inherits, logical(1), what = "al_stop"))) {
    stop("The stopping rule must be one of the stop_*() rules or a list of ",
         "them.", call. = FALSE)
  }
  rule
}
