#' Active learning with real labels
#'
#' The loop for a real labelling project:
#'
#' 1. `al_start()` takes all observations and the labels known so far, and
#'    trains the model.
#' 2. `al_query()` returns the rows that should be labelled next.
#' 3. Someone labels these rows.
#' 4. `al_update()` adds the labels and retrains the model. Continue with
#'    step 2 until the budget is used up or a [stopping rule][stop_rules]
#'    applies.
#'
#' The session is an ordinary R object. Save it with [saveRDS()] while you
#' wait for labels.
#'
#' Without any labels there is no model yet. The first batch can then be
#' chosen with [query_random()] or [query_coreset()].
#'
#' @param x Predictors of all observations, labelled or not: a data frame or a
#'   matrix with one row per observation.
#' @param y Labels, one per row of `x`, with `NA` for unlabelled observations.
#' @param model An [al_model()].
#' @param classes All classes. Needed when some class has no label yet and `y`
#'   is not a factor with all levels.
#'
#' @return `al_start()` and `al_update()` return an object of class
#'   `al_session`, a list with `x`, `y`, `model`, `classes`, `fitted` (the
#'   trained model) and `history`, a data frame with one row per training
#'   round: `round`, `n_labeled`, `kappa` (agreement of the predictions for
#'   all observations with those of the previous round) and the number of
#'   labels per class, `n_<class>`.
#'
#'   `al_query()` returns row numbers of `x`.
#'
#'   `predict()` returns a factor or a matrix of class probabilities.
#' @seealso [query_strategies], [stop_rules], [al_simulate()] to compare
#'   strategies on labelled data
#' @examples
#' set.seed(1)
#' x <- iris[, 1:4]
#' truth <- iris$Species   # in practice unknown
#'
#' # Only six observations are labelled at first
#' y <- truth
#' y[-c(1, 2, 51, 52, 101, 102)] <- NA
#' s <- al_start(x, y, model_nb())
#'
#' rows <- al_query(s, query_margin(), n = 5)
#' rows
#' # ... label these rows, then:
#' s <- al_update(s, rows, truth[rows])
#' s
#' mean(predict(s) == truth)
#' @export
al_start <- function(x, y, model, classes = NULL) {
  if (!inherits(model, "al_model")) {
    stop("`model` must be created with al_model() or model_nb().",
         call. = FALSE)
  }
  x <- al_check_x(x)
  if (length(y) != nrow(x)) {
    stop(sprintf("`y` has length %d but `x` has %d rows.", length(y), nrow(x)),
         call. = FALSE)
  }
  if (is.null(classes)) {
    classes <- if (is.factor(y)) levels(y) else sort(unique(as.character(y)))
  }
  classes <- as.character(classes)
  if (length(classes) < 2L || anyNA(classes) || anyDuplicated(classes)) {
    stop("At least two different classes are needed. Name all of them with ",
         "`classes` if they do not all occur in `y`.", call. = FALSE)
  }
  session <- structure(
    list(x = x, y = al_as_label(y, classes), model = model, classes = classes,
         fitted = NULL, pred = NULL, history = NULL),
    class = "al_session"
  )
  al_train(session)
}

al_check_x <- function(x) {
  if (is.data.frame(x)) {
    x <- as.data.frame(x)
  } else if (!is.matrix(x)) {
    stop("`x` must be a data frame or a matrix.", call. = FALSE)
  }
  if (nrow(x) == 0L || ncol(x) == 0L) {
    stop("`x` is empty.", call. = FALSE)
  }
  x
}

al_as_label <- function(y, classes) {
  f <- factor(as.character(y), levels = classes)
  bad <- unique(as.character(y)[is.na(f) & !is.na(y)])
  if (length(bad)) {
    stop("Unknown class(es): ", paste(bad, collapse = ", "), ".",
         call. = FALSE)
  }
  f
}

# Cohen's kappa of two factors with the same levels.
al_kappa <- function(a, b) {
  tab <- table(a, b) / length(a)
  po <- sum(diag(tab))
  pe <- sum(rowSums(tab) * colSums(tab))
  if (pe >= 1) 1 else (po - pe) / (1 - pe)
}

al_train <- function(session) {
  lab <- which(!is.na(session$y))
  if (!length(lab)) {
    return(session)
  }
  session$fitted <- al_fit(session$model, session$x[lab, , drop = FALSE],
                           session$y[lab])
  previous <- session$pred
  session$probs <- al_probs(session$model, session$fitted, session$x,
                            session$classes)
  session$pred <- al_class(session$probs)
  counts <- tabulate(session$y[lab], length(session$classes))
  names(counts) <- paste0("n_", session$classes)
  row <- data.frame(
    round = NROW(session$history), n_labeled = length(lab),
    kappa = if (is.null(previous)) NA_real_ else al_kappa(previous, session$pred),
    as.list(counts), check.names = FALSE
  )
  session$history <- rbind(session$history, row)
  session
}

# What a strategy gets to see.
al_state <- function(session) {
  pool <- which(is.na(session$y))
  lab <- which(!is.na(session$y))
  list(pool = pool, x_pool = session$x[pool, , drop = FALSE],
       probs = if (is.null(session$probs)) NULL else
         session$probs[pool, , drop = FALSE],
       x_labeled = session$x[lab, , drop = FALSE],
       y_labeled = session$y[lab], classes = session$classes,
       model = session$model, fitted = session$fitted$object)
}

al_check_session <- function(session) {
  if (!inherits(session, "al_session")) {
    stop("`session` must be created with al_start().", call. = FALSE)
  }
}

#' @param session An `al_session`.
#' @param strategy A [query strategy][query_strategies].
#' @param n Number of observations to label next. If fewer are left, all of
#'   them are returned.
#' @rdname al_start
#' @export
al_query <- function(session, strategy = query_margin(), n = 10L) {
  al_check_session(session)
  if (!inherits(strategy, "al_strategy")) {
    stop("`strategy` must be one of the query_*() strategies.", call. = FALSE)
  }
  if (!is.numeric(n) || length(n) != 1L || !is.finite(n) || n < 1) {
    stop("`n` must be a single number >= 1.", call. = FALSE)
  }
  if (strategy$needs_model && is.null(session$fitted)) {
    stop("There are no labels yet, so there is no model. Choose the first ",
         "observations with query_random() or query_coreset().", call. = FALSE)
  }
  state <- al_state(session)
  n <- min(as.integer(n), length(state$pool))
  if (n == 0L) {
    return(integer())
  }
  state$pool[strategy$select(state, n)]
}

#' @param rows Row numbers of the newly labelled observations.
#' @param labels Their labels, in the same order. Observations labelled `NA`
#'   stay unlabelled.
#' @rdname al_start
#' @export
al_update <- function(session, rows, labels) {
  al_check_session(session)
  if (!is.numeric(rows) || anyNA(rows) || anyDuplicated(rows) ||
      !all(rows %in% seq_along(session$y))) {
    stop("`rows` must contain different row numbers of `x`.", call. = FALSE)
  }
  if (length(labels) != length(rows)) {
    stop("`rows` and `labels` must have the same length.", call. = FALSE)
  }
  if (any(!is.na(session$y[rows]))) {
    stop("Some of these rows are already labelled.", call. = FALSE)
  }
  labels <- al_as_label(labels, session$classes)
  if (all(is.na(labels))) {
    return(session)
  }
  session$y[rows] <- labels
  al_train(session)
}

#' @param object An `al_session`.
#' @param new_data Predictors of new observations. If `NULL`, all observations
#'   of the session are predicted.
#' @param type `"class"` or `"prob"`.
#' @param ... Not used.
#' @rdname al_start
#' @export
predict.al_session <- function(object, new_data = NULL,
                               type = c("class", "prob"), ...) {
  type <- match.arg(type)
  if (is.null(object$fitted)) {
    stop("There are no labels yet, so there is no model.", call. = FALSE)
  }
  p <- if (is.null(new_data)) {
    object$probs
  } else {
    al_probs(object$model, object$fitted, al_check_x(new_data), object$classes)
  }
  if (type == "prob") p else al_class(p)
}

#' @export
print.al_session <- function(x, ...) {
  n_lab <- sum(!is.na(x$y))
  cat("<al_session>\n")
  cat("  model    : ", x$model$name, "\n", sep = "")
  cat("  labelled : ", n_lab, " of ", length(x$y), "\n", sep = "")
  cat("  classes  : ",
      paste0(x$classes, " (", tabulate(x$y, length(x$classes)), ")",
             collapse = ", "), "\n", sep = "")
  cat("  trained  : ", NROW(x$history), " time(s)\n", sep = "")
  invisible(x)
}
