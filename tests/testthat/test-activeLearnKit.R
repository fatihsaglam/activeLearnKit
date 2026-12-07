x <- as.matrix(iris[, 1:4])
truth <- iris$Species
start <- function(rows = c(1:3, 51:53, 101:103), data = x) {
  y <- truth
  y[-rows] <- NA
  al_start(data, y, model_nb())
}
imbalanced <- function(n = 800) {
  y <- factor(sample(c("maj", "min"), n, TRUE, prob = c(0.95, 0.05)))
  list(x = cbind(a = rnorm(n, 1.8 * (y == "min")),
                 b = rnorm(n, 1.8 * (y == "min"))), y = y)
}
# A state with given probabilities, for checking scores by hand
state_of <- function(p, y = factor(colnames(p), levels = colnames(p))) {
  list(probs = p, classes = colnames(p), y_labeled = y,
       x_pool = matrix(seq_len(nrow(p))), x_labeled = matrix(0, length(y), 1))
}

# models -----------------------------------------------------------------------

test_that("naive Bayes matches a direct calculation and classifies iris", {
  f <- al_nb_fit(x, truth)
  p <- al_nb_predict(f, x)
  expect_equal(rowSums(p), rep(1, 150))
  expect_gt(mean(al_class(p) == truth), 0.93)
  d <- sapply(1:3, function(k) {
    prod(dnorm(x[60, ], f$mu[k, ], sqrt(f$var[k, ]))) / 3
  })
  expect_equal(unname(p[60, ]), d / sum(d))
})

test_that("unknown classes get probability 0 and one class gives 1", {
  s <- start(c(1:3, 51:53))
  p <- predict(s, type = "prob")
  expect_equal(colnames(p), levels(truth))
  expect_true(all(p[, "virginica"] == 0))
  one <- start(1)
  expect_true(all(predict(one) == "setosa"))
})

test_that("custom models can return vectors, data frames and .pred_ columns", {
  two <- droplevels(truth[1:100])
  y <- two
  y[-c(1:5, 51:55)] <- NA
  base <- al_start(x[1:100, ], y, model_nb())
  vec <- al_model(al_nb_fit, function(m, x) al_nb_predict(m, x)[, 2])
  expect_equal(predict(al_start(x[1:100, ], y, vec), type = "prob"),
               predict(base, type = "prob"))
  tidy <- al_model(al_nb_fit, function(m, x) {
    p <- as.data.frame(al_nb_predict(m, x))[, 2:1]
    setNames(p, paste0(".pred_", names(p)))
  })
  expect_equal(predict(al_start(x[1:100, ], y, tidy), type = "prob"),
               predict(base, type = "prob"))
  bad <- al_model(al_nb_fit, function(m, x) al_nb_predict(m, x) * 2)
  expect_error(al_start(x[1:100, ], y, bad), "sum to 1")
  noname <- al_model(al_nb_fit, function(m, x) unname(al_nb_predict(m, x)))
  expect_error(al_start(x[1:100, ], y, noname), "named after each class")
  expect_error(al_model(1, 2), "functions")
})

# strategies -------------------------------------------------------------------

p3 <- rbind(c(0.8, 0.1, 0.1), c(0.5, 0.5, 0), c(0.4, 0.3, 0.3))
colnames(p3) <- c("a", "b", "c")

test_that("uncertainty scores follow their definitions", {
  st <- state_of(p3)
  expect_equal(query_lc()$score(st), c(0.2, 0.5, 0.6))
  expect_equal(query_margin()$score(st), c(0.3, 1, 0.9))
  expect_equal(query_entropy()$score(st),
               c(-sum(p3[1, ] * log(p3[1, ])), log(2),
                 -sum(p3[3, ] * log(p3[3, ]))))
  expect_equal(query_margin()$select(st, 2), c(2, 3))
})

test_that("committee disagreement is computed correctly", {
  fixed <- function(p) al_model(function(x, y) NULL, function(m, x) p)
  a <- rbind(c(0.9, 0.1), c(0.6, 0.4))
  b <- rbind(c(0.9, 0.1), c(0.2, 0.8))
  colnames(a) <- colnames(b) <- c("u", "v")
  st <- state_of(a)
  ve <- query_committee(models = list(fixed(a), fixed(b)))
  expect_equal(ve$score(st), c(0, log(2)))
  kl <- query_committee(models = list(fixed(a), fixed(b)), measure = "kl")
  avg <- (a[2, ] + b[2, ]) / 2
  direct <- (sum(a[2, ] * log(a[2, ] / avg)) + sum(b[2, ] * log(b[2, ] / avg))) / 2
  expect_equal(kl$score(st), c(0, direct))
  expect_error(query_committee(size = 1), "size")
  expect_error(query_committee(models = list(1)), "al_model")
})

test_that("coreset picks the farthest points one after another", {
  st <- list(x_pool = matrix(c(1, 2, 10, 11, -5)), x_labeled = matrix(0),
             probs = NULL)
  expect_equal(query_coreset()$select(st, 2), c(4, 5))
  st$x_labeled <- matrix(0, 0, 1)
  # centre is 3.8, the closest value is 2
  expect_equal(query_coreset()$select(st, 3), c(2, 4, 5))
  expect_setequal(query_coreset()$select(st, 5), 1:5)
})

test_that("density downweights outliers", {
  st <- state_of(rbind(c(.5, .5), c(.5, .5), c(.5, .5),
                       c(.5, .5)) |> `colnames<-`(c("u", "v")))
  st$x_pool <- matrix(c(0, 0.1, 0.2, 9))
  expect_equal(which.min(query_density()$score(st)), 4)
  expect_equal(query_density(beta = 0)$score(st), query_entropy()$score(st))
})

test_that("blocks do not change distance results", {
  a <- matrix(rnorm(60), 20)
  f <- function(d) rowMeans(sqrt(d))
  expect_equal(al_by_block(a, a, f, block = 7), al_by_block(a, a, f))
  expect_equal(sqrt(al_dist2(a, a)), unname(as.matrix(dist(a))),
               tolerance = 1e-6)
})

test_that("balanced queries fill the gap of the rare class", {
  p <- rbind(c(0.5, 0.5), c(0.55, 0.45), c(0.1, 0.9), c(0.05, 0.95))
  colnames(p) <- c("maj", "min")
  y <- factor(c(rep("maj", 8), "min", "min"))
  st <- state_of(p, y)
  expect_setequal(query_balanced(lambda = 5)$select(st, 2), 3:4)
  expect_setequal(query_balanced(lambda = 0)$select(st, 2), 1:2)
  expect_error(query_balanced(query_random()), "based on a score")
  expect_error(query_balanced(lambda = -1), "lambda")
})

test_that("every strategy returns distinct unlabelled rows", {
  set.seed(1)
  s <- start()
  all <- list(query_random(), query_lc(), query_margin(), query_entropy(),
              query_committee(), query_committee(measure = "kl"),
              query_coreset(), query_density(), query_balanced(),
              query_balanced(query_committee()),
              query_custom(function(state) state$probs[, "virginica"]))
  for (q in all) {
    r <- al_query(s, q, n = 12)
    expect_length(unique(r), 12)
    expect_true(all(is.na(s$y[r])))
    expect_output(print(q), "al_strategy")
  }
  expect_error(al_query(s, query_custom(function(state) 1)), "one number per")
})

test_that("factors are supported by distance-based strategies", {
  df <- data.frame(u = rnorm(20), g = factor(rep(c("p", "q"), 10)))
  y <- factor(rep(NA, 20), levels = c("k1", "k2"))
  s <- al_start(df, y, model_nb())
  expect_length(al_query(s, query_coreset(), 4), 4)
})

# session ----------------------------------------------------------------------

test_that("the labelling loop keeps track of labels and history", {
  s <- start()
  r <- al_query(s, query_margin(), 5)
  s2 <- al_update(s, r, truth[r])
  expect_equal(sum(!is.na(s2$y)), 14)
  expect_equal(s2$y[r], truth[r])
  expect_equal(s2$history$n_labeled, c(9, 14))
  expect_equal(s2$history$round, 0:1)
  expect_true(is.na(s2$history$kappa[1]))
  expect_equal(sum(s2$history[2, paste0("n_", levels(truth))]), 14)
  expect_error(al_update(s2, r, truth[r]), "already labelled")
  expect_error(al_update(s, 10, "tulip"), "Unknown class")
  expect_error(al_update(s, c(10, 10), truth[c(10, 10)]), "different row")
  expect_error(al_update(s, 10:11, "setosa"), "same length")
  # NA labels leave the observation in the pool
  s3 <- al_update(s, 10:11, c("setosa", NA))
  expect_equal(sum(!is.na(s3$y)), 10)
  expect_output(print(s2), "14 of 150")
})

test_that("matrices and data frames give the same result", {
  expect_equal(predict(start(), type = "prob"),
               predict(start(data = iris[, 1:4]), type = "prob"))
  expect_equal(predict(start(), x[5:9, ]), predict(start())[5:9])
})

test_that("a session can start without labels", {
  s <- al_start(x, rep(NA, 150), model_nb(), classes = levels(truth))
  expect_error(al_query(s, query_margin()), "no labels yet")
  expect_error(predict(s), "no labels yet")
  r <- al_query(s, query_coreset(), 6)
  s <- al_update(s, r, truth[r])
  expect_equal(s$history$n_labeled, 6)
  expect_error(al_start(x, rep(NA, 150), model_nb()), "two different classes")
})

test_that("querying an exhausted pool returns what is left", {
  s <- start(1:148)
  expect_setequal(al_query(s, query_margin(), 10), 149:150)
  s <- al_update(s, 149:150, truth[149:150])
  expect_length(al_query(s, query_margin(), 10), 0)
  expect_true(al_should_stop(s, stop_budget(1000)))
})

# stopping ---------------------------------------------------------------------

test_that("kappa is correct", {
  a <- factor(c("u", "u", "v", "v"))
  b <- factor(c("u", "v", "v", "v"))
  expect_equal(al_kappa(a, a), 1)
  expect_equal(al_kappa(a, b), (0.75 - 0.5) / 0.5)
})

test_that("stopping rules work", {
  s <- start()
  expect_false(al_should_stop(s, stop_budget(10)))
  expect_true(al_should_stop(s, stop_budget(9)))
  expect_true(al_should_stop(s, list(stop_budget(100), stop_budget(9))))
  expect_false(al_should_stop(s, stop_stable(0.5, 1)))
  s$history <- data.frame(kappa = c(NA, 0.5, 0.99, 1))
  expect_true(al_should_stop(s, stop_stable(0.99, 2)))
  expect_false(al_should_stop(s, stop_stable(0.99, 3)))
  expect_true(al_should_stop(s, stop_metric(x, truth, 0.5)))
  expect_false(al_should_stop(s, stop_metric(x, truth, 1.1, "accuracy")))
  expect_error(stop_metric(x, truth, 0.5, "nope"), "Unknown metric")
  expect_error(al_should_stop(s, 1), "stop_")
  expect_output(print(stop_stable()), "kappa")
})

# simulation -------------------------------------------------------------------

test_that("metrics match hand calculations", {
  tr <- factor(c("a", "a", "b", "b", "b"), levels = c("a", "b", "c"))
  pr <- factor(c("a", "b", "b", "b", "a"), levels = c("a", "b", "c"))
  m <- lapply(al_metrics(), function(f) f(tr, pr, NULL))
  expect_equal(m$accuracy, 3 / 5)
  expect_equal(m$balanced_accuracy, mean(c(1 / 2, 2 / 3)))
  expect_equal(m$macro_f1, mean(c(1 / 2, 2 / 3)))
  expect_equal(m$min_recall, 1 / 2)
})

test_that("simulations are paired, reproducible and respect the budget", {
  run <- function() {
    set.seed(3)
    al_simulate(x, truth, model_nb(), list(query_random(), m = query_margin()),
                n_init = 6, batch = 7, budget = 25, reps = 2,
                stop = stop_budget(15))
  }
  r <- run()
  expect_equal(r, run())
  expect_equal(levels(r$strategy), c("random", "m"))
  expect_equal(unique(r$n_labeled), c(6, 13, 20, 25))
  first <- r[r$round == 0, ]
  expect_equal(first$accuracy[first$strategy == "m"],
               first$accuracy[first$strategy == "random"])
  expect_equal(r$stopped, r$n_labeled >= 15)
  expect_equal(rowSums(r[paste0("n_", levels(truth))]), r$n_labeled,
               ignore_attr = TRUE)
  sm <- summary(r)
  expect_equal(nrow(sm), 6)
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_silent(plot(r))
  expect_silent(plot(r, "n_setosa", main = "x"))
  expect_error(plot(r, "nope"), "must be one of")
})

test_that("the area is the average height of the curve", {
  r <- structure(
    data.frame(strategy = factor("s"), rep = 1, round = 0:2,
               n_labeled = c(10, 20, 40), accuracy = c(0, 1, 1)),
    class = c("al_curves", "data.frame"), metrics = "accuracy"
  )
  expect_equal(al_area(r, "accuracy")$area, (5 + 20) / 30)
})

test_that("stratified starts contain every class and inputs are checked", {
  set.seed(4)
  d <- imbalanced(300)
  r <- al_simulate(d$x, d$y, model_nb(), query_random(), n_init = 2, batch = 5,
                   budget = 10, reps = 5, init = "stratified")
  expect_true(all(r$n_min >= 1 & r$n_maj >= 1))
  sim <- function(...) al_simulate(d$x, d$y, model_nb(), ...)
  expect_error(sim(budget = 1000), "fewer than `budget`")
  expect_error(sim(budget = 5), "smaller than")
  expect_error(sim(list(query_lc(), query_lc())), "different names")
  expect_error(sim(n_init = 1, init = "stratified"), "number of classes")
  expect_error(sim(test = 1), "test")
})

test_that("balanced queries find more of a rare class than random ones", {
  skip_on_cran()
  set.seed(5)
  d <- imbalanced(1500)
  r <- al_simulate(d$x, d$y, model_nb(),
                   list(query_random(), query_balanced()), n_init = 10,
                   batch = 10, budget = 80, reps = 5, init = "stratified")
  n <- tapply(r$n_min[r$n_labeled == 80], r$strategy[r$n_labeled == 80], mean)
  expect_gt(n[["balanced_entropy"]], 2 * n[["random"]])
})
