#' Connect a classifier
#'
#' Active learning retrains a classifier whenever new labels arrive.
#' `al_model()` describes how to do this for any classifier with two functions.
#' `model_nb()` is a small built-in Gaussian naive Bayes classifier for
#' numeric predictors, useful for examples and as a fast baseline.
#'
#' `fit` is only called with the classes that have been labelled so far. A
#' class that the model does not know yet gets probability 0. While only one
#' class has been labelled `fit` is not called at all and that class gets
#' probability 1.
#'
#' @param fit A function `function(x, y)` that trains the classifier and
#'   returns it. `x` contains the labelled rows of the data, in the format
#'   given to [al_start()], and `y` is a factor without unused levels.
#' @param predict A function `function(model, x)` that returns class
#'   probabilities: a matrix or data frame with one row per row of `x` and one
#'   column per class, named by the class. A prefix `.pred_` in the column
#'   names (tidymodels) is removed. For two classes a vector with the
#'   probability of the second class is also accepted.
#' @param name A short label used when printing.
#'
#' @return An object of class `al_model`.
#' @examples
#' # Logistic regression for two classes
#' logistic <- al_model(
#'   fit = function(x, y) {
#'     suppressWarnings(glm(y ~ ., data = data.frame(x, y = y), family = binomial))
#'   },
#'   predict = function(model, x) {
#'     predict(model, data.frame(x), type = "response")
#'   },
#'   name = "logistic regression"
#' )
#' logistic
#'
#' model_nb()
#' @export
al_model <- function(fit, predict, name = "custom") {
  if (!is.function(fit) || !is.function(predict)) {
    stop("`fit` and `predict` must be functions.", call. = FALSE)
  }
  structure(list(fit = fit, predict = predict, name = as.character(name)[1L]),
            class = "al_model")
}

#' @rdname al_model
#' @export
model_nb <- function() {
  al_model(fit = al_nb_fit, predict = al_nb_predict,
           name = "Gaussian naive Bayes")
}

#' @export
print.al_model <- function(x, ...) {
  cat("<al_model> ", x$name, "\n", sep = "")
  invisible(x)
}

# Gaussian naive Bayes. The variances of each class are shrunk towards the
# overall variance with the weight of one observation, so that classes with a
# single observation work too.
al_nb_fit <- function(x, y) {
  x <- as.matrix(x)
  if (!is.numeric(x)) {
    stop("model_nb() needs numeric predictors.", call. = FALSE)
  }
  n <- tabulate(y, nlevels(y))
  mu <- rowsum(x, as.integer(y)) / n
  ss <- rowsum((x - mu[as.integer(y), , drop = FALSE])^2, as.integer(y))
  overall <- colMeans(sweep(x, 2L, colMeans(x))^2)
  overall <- pmax(overall, 1e-9 * max(overall, 1))
  list(classes = levels(y), log_prior = log(n / sum(n)), mu = mu,
       var = sweep(ss, 2L, overall, `+`) / (n + 1))
}

al_nb_predict <- function(model, x) {
  x <- as.matrix(x)
  lp <- vapply(seq_along(model$classes), function(k) {
    v <- model$var[k, ]
    z <- sweep(x, 2L, model$mu[k, ])^2
    model$log_prior[k] - 0.5 * (sum(log(v)) + drop(z %*% (1 / v)))
  }, numeric(nrow(x)))
  lp <- matrix(lp, nrow = nrow(x))
  p <- exp(lp - apply(lp, 1L, max))
  p <- p / rowSums(p)
  colnames(p) <- model$classes
  p
}

# Train on labelled rows. The result remembers which classes it knows.
al_fit <- function(model, x, y) {
  y <- droplevels(y)
  list(classes = levels(y),
       object = if (nlevels(y) > 1L) model$fit(x, y) else NULL)
}

# Class probabilities with one column for every class in `classes`.
al_probs <- function(model, fitted, x, classes) {
  n <- nrow(x)
  out <- matrix(0, n, length(classes), dimnames = list(NULL, classes))
  known <- fitted$classes
  if (length(known) == 1L) {
    out[, known] <- 1
    return(out)
  }
  if (n == 0L) {
    return(out)
  }
  p <- model$predict(fitted$object, x)
  if (is.numeric(p) && (is.null(dim(p)) || length(dim(p)) == 1L) &&
      length(p) == n && length(known) == 2L) {
    p <- cbind(1 - as.vector(p), as.vector(p))
    colnames(p) <- known
  }
  p <- as.matrix(p)
  if (!is.numeric(p) || nrow(p) != n) {
    stop("The `predict` function of the model must return one row of class ",
         "probabilities per observation.", call. = FALSE)
  }
  colnames(p) <- sub("^\\.pred_", "", colnames(p))
  if (is.null(colnames(p)) || !all(known %in% colnames(p))) {
    stop("The class probabilities need one column named after each class: ",
         paste(known, collapse = ", "), ".", call. = FALSE)
  }
  p <- p[, known, drop = FALSE]
  if (anyNA(p) || any(p < -1e-8) || any(abs(rowSums(p) - 1) > 0.01)) {
    stop("The `predict` function of the model must return probabilities that ",
         "sum to 1, without missing values.", call. = FALSE)
  }
  p <- pmax(p, 0)
  out[, known] <- p / rowSums(p)
  out
}

al_class <- function(p) {
  factor(colnames(p)[max.col(p, ties.method = "first")], levels = colnames(p))
}
