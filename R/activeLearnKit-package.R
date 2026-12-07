#' activeLearnKit: Pool-Based Active Learning for Classification
#'
#' Labels are often expensive while unlabelled data are plentiful. Active
#' learning lets the model choose which observations should be labelled next.
#'
#' * Connect any classifier with [al_model()].
#' * Choose a [query strategy][query_strategies].
#' * Label real data with [al_start()], [al_query()] and [al_update()], and
#'   decide when to finish with a [stopping rule][stop_rules].
#' * Compare strategies on labelled data with [al_simulate()].
#'
#' @keywords internal
#' @importFrom stats predict
"_PACKAGE"
