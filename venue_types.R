# =================================================================
# Venue Types (Kaggle, large dataset) - Exercise 2, Group 55
# Same framework as primary_tumor.R / har_1.Rmd:
#   seed 42, stratified 80/20 holdout, 5-fold CV on the 80 %,
#   kNN + decision tree + Naive Bayes/TAN, same 4 metrics.
# NOTE: first draft written with Claude (genAI) -> document in report.
# =================================================================

library(readr)
library(dplyr)
library(magrittr)
library(tidymodels)
library(bnclassify)
library(ggplot2)

set.seed(42)
data_dir    <- "data"                # folder with the 3 Kaggle CSV files
results_dir <- "results"
dir.create(results_dir, showWarnings = FALSE)

# metric used to pick the "best" setting - SAME for all classifiers
# macro-F1: classes are unequal in size, and it is the Kaggle metric
# (group decision). Our own f1_macro (see section 3), NOT yardstick's
# f_meas, which ignores classes that are never predicted.
select_metric <- "f1_macro"


# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
venue  <- read_csv(file.path(data_dir, "VenueTypesID.shuf.lrn.csv"))
kaggle <- read_csv(file.path(data_dir, "VenueTypesID.shuf.tes.csv"))  # no class

# "-" in column names causes trouble in formulas -> n-bank-100m becomes n.bank.100m
names(venue)  <- make.names(names(venue))
names(kaggle) <- make.names(names(kaggle))

venue %<>% rename(target = class) %>% mutate(target = factor(target))
table(venue$target)   # 1: 4009, 2: 2725, 3: 2198, 4: 1641


# ---------------------------------------------------------------
# 2. Preprocessing that is the same for every classifier
# ---------------------------------------------------------------
# a) opening/closing hour: missing mostly because has.opening.hours = "no"
#    (structurally missing, not random) -> code as -1 instead of imputing a mean
table(venue$has.opening.hours, is.na(venue$opens.at.h))
fill_hours <- function(df) {
  df %>% mutate(across(c(opens.at.h, closes.at.h), ~ replace_na(.x, -1)))
}
venue  <- fill_hours(venue)
kaggle <- fill_hours(kaggle)

# b) text columns -> factors with the same levels in both files
#    (the Kaggle test file has levels never seen in training,
#     e.g. smoking = "other", delivery = "only")
cat_cols <- names(kaggle)[sapply(kaggle, is.character)]
for (col in cat_cols) {
  lv <- union(unique(venue[[col]]), unique(kaggle[[col]]))
  venue[[col]]  <- factor(venue[[col]],  levels = lv)
  kaggle[[col]] <- factor(kaggle[[col]], levels = lv)
}

# ID is not a feature
venue_ids  <- venue$ID;  venue  %<>% select(-ID)
kaggle_ids <- kaggle$ID; kaggle %<>% select(-ID)


# ---------------------------------------------------------------
# 3. Holdout split + CV folds + metrics (as in the other datasets)
# ---------------------------------------------------------------
split <- initial_split(venue, strata = target, prop = 0.8)
train <- training(split); test <- testing(split)
folds <- vfold_cv(train, v = 5, strata = target)

bal_accuracy2 <- metric_tweak("bal_accuracy2", bal_accuracy,
                              estimator = "macro_weighted")
# --- macro-F1 exactly as Kaggle computes it -------------------------
# yardstick's f_meas DROPS classes that are never predicted (precision
# undefined) and averages over the rest. A model that predicts only
# "restaurant" then gets F1 = 0.55 instead of 0.14. Kaggle counts such
# classes as F1 = 0. So we define our own macro-F1 that does the same.
f1_macro_vec <- function(truth, estimate, estimator = NULL, na_rm = TRUE,
                         case_weights = NULL, ...) {
  if (na_rm) {
    keep <- !is.na(truth) & !is.na(estimate)
    truth <- truth[keep]; estimate <- estimate[keep]
  }
  f1 <- sapply(levels(truth), function(k) {
    tp <- sum(estimate == k & truth == k)
    fp <- sum(estimate == k & truth != k)
    fn <- sum(estimate != k & truth == k)
    if (tp == 0) 0 else 2 * tp / (2 * tp + fp + fn)
  })
  mean(f1)
}
f1_macro <- function(data, ...) UseMethod("f1_macro")
f1_macro <- new_class_metric(f1_macro, direction = "maximize")
f1_macro.data.frame <- function(data, truth, estimate, estimator = NULL,
                                na_rm = TRUE, case_weights = NULL, ...) {
  class_metric_summarizer(name = "f1_macro", fn = f1_macro_vec, data = data,
                          truth = !!enquo(truth), estimate = !!enquo(estimate),
                          na_rm = na_rm, case_weights = !!enquo(case_weights))
}

metrics_set <- metric_set(yardstick::roc_auc, yardstick::accuracy,
                          yardstick::f_meas, bal_accuracy2, f1_macro)

# quick sanity check: a model predicting only class 1 must score low
toy <- tibble(truth = factor(c(1, 2, 3, 4, 1), levels = 1:4),
              pred  = factor(c(1, 1, 1, 1, 1), levels = 1:4))
print(f1_macro(toy, truth, pred))   # should be about 0.14, not 0.57

runtimes <- tibble(classifier = character(), step = character(), seconds = numeric())
add_time <- function(rt, classifier, step, t) {
  bind_rows(rt, tibble(classifier = classifier, step = step, seconds = t[["elapsed"]]))
}

# 1-SE rule, same logic as Pedro's decision-tree code (primary_tumor/models.R):
# best mean minus its std. error = cut-off; among all settings above the
# cut-off take the simplest one (order given in ...), ties -> higher mean
select_1se <- function(res, metric, ...) {
  tbl <- collect_metrics(res) %>% filter(.metric == metric)
  top <- tbl %>% slice_max(mean, n = 1, with_ties = FALSE)
  tbl %>% filter(mean >= top$mean - top$std_err) %>%
    arrange(..., desc(mean)) %>% slice(1)
}

# helper: CV result of the chosen setting + its holdout result in one table
cv_vs_holdout <- function(res, best, last, name) {
  cv <- collect_metrics(res) %>%
    filter(.config == best$.config) %>%
    select(.metric, cv_mean = mean, cv_std_err = std_err)
  ho <- collect_metrics(last) %>% select(.metric, holdout = .estimate)
  left_join(cv, ho, by = ".metric") %>% mutate(classifier = name)
}


# ---------------------------------------------------------------
# 4. kNN  (+ experiment: with vs. without scaling)
# ---------------------------------------------------------------
# kNN needs numbers only -> one-hot encode the factors.
# step_zv drops dummy columns that are always 0 in training.
rec_knn <- recipe(target ~ ., data = train) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors()) |>
  step_normalize(all_numeric_predictors())

mod_knn <- nearest_neighbor(mode = "classification", neighbors = tune(),
                            weight_func = tune(), dist_power = tune()) |>
  set_engine("kknn")

# Large data set -> only k is tuned (group decision, same as HAR);
# weight_func and dist_power fixed as in the HAR script.
# k values = the common grid of all data sets (1-21) + larger k,
# because the optimum for Venue lies above 21.
grid_knn <- tidyr::crossing(neighbors   = c(1, 3, 5, 7, 9, 11, 15, 21, 41, 61, 81),
                            weight_func = "triangular",
                            dist_power  = 1)

ctrl <- control_grid(save_pred = FALSE, verbose = TRUE)

wf_knn <- workflow() |> add_recipe(rec_knn) |> add_model(mod_knn)

t <- system.time(
  res_knn <- tune_grid(wf_knn, resamples = folds, grid = grid_knn,
                       metrics = metrics_set, control = ctrl))
runtimes <- add_time(runtimes, "kNN", "CV tuning (11 settings x 5 folds)", t)

write_csv(collect_metrics(res_knn), file.path(results_dir, "venue_knn_cv.csv"))
autoplot(res_knn, metric = select_metric)
ggsave(file.path(results_dir, "venue_knn_params.png"), width = 7, height = 4)


# ---- 4b. Scaling experiment ----------------------------------------
# The kknn package ALWAYS standardises the features internally
# (scale = TRUE, also when predicting) - so with kknn, "with" and
# "without" step_normalize give identical results (we checked this).
# For a real comparison we use class::knn, a plain kNN without any
# internal scaling, on exactly the same CV folds.

macro_f1 <- function(truth, pred) {
  f1 <- sapply(levels(truth), function(k) {
    tp <- sum(pred == k & truth == k)
    prec <- tp / max(sum(pred == k), 1); rec <- tp / max(sum(truth == k), 1)
    if (prec + rec == 0) 0 else 2 * prec * rec / (prec + rec)
  })
  mean(f1)
}

rec_knn_raw <- recipe(target ~ ., data = train) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors())                      # same, but NO normalisation

plain_knn_cv <- function(rec, label, k_values = c(1, 5, 11, 21, 41, 61, 81)) {
  out <- list()
  for (j in seq_len(nrow(folds))) {
    fold_train <- analysis(folds$splits[[j]])
    fold_val   <- assessment(folds$splits[[j]])
    p   <- prep(rec, training = fold_train)      # learn steps on training fold only
    xtr <- bake(p, fold_train)
    xva <- bake(p, fold_val)
    Xtr <- as.matrix(select(xtr, -target))
    Xva <- as.matrix(select(xva, -target))
    for (k in k_values) {
      pred <- class::knn(Xtr, Xva, cl = xtr$target, k = k)
      out[[length(out) + 1]] <- tibble(
        scaling = label, neighbors = k, fold = j,
        accuracy = mean(pred == xva$target),
        macro_f1 = macro_f1(xva$target, pred))
    }
  }
  bind_rows(out)
}

set.seed(42)
t <- system.time(knn_scaling_raw <- bind_rows(
  plain_knn_cv(rec_knn,     "normalised"),
  plain_knn_cv(rec_knn_raw, "none")))
runtimes <- add_time(runtimes, "kNN (class::knn)", "scaling experiment, 2 x 7 k x 5 folds", t)

knn_scaling <- knn_scaling_raw %>%
  tidyr::pivot_longer(c(accuracy, macro_f1), names_to = "metric") %>%
  group_by(scaling, neighbors, metric) %>%
  summarise(mean = mean(value), std_err = sd(value) / sqrt(n()), .groups = "drop")
print(knn_scaling, n = Inf)
write_csv(knn_scaling, file.path(results_dir, "venue_knn_scaling.csv"))

ggplot(knn_scaling, aes(neighbors, mean, colour = scaling)) +
  geom_line() + geom_point() +
  facet_wrap(~ metric) +
  labs(x = "k (neighbours)", y = "5-fold CV mean",
       title = "Venue Types - plain kNN with and without scaling")
ggsave(file.path(results_dir, "venue_knn_scaling.png"), width = 8, height = 4)

best_knn  <- select_1se(res_knn, select_metric, desc(neighbors))   # larger k = simpler
final_knn <- finalize_workflow(wf_knn, best_knn)
t <- system.time(last_knn <- last_fit(final_knn, split, metrics = metrics_set))
runtimes <- add_time(runtimes, "kNN", "final fit + holdout prediction", t)

knn_summary <- cv_vs_holdout(res_knn, best_knn, last_knn, "kNN")
print(knn_summary)
table(True = test$target, Predicted = collect_predictions(last_knn)$.pred_class)


# ---------------------------------------------------------------
# 5. Decision tree
# ---------------------------------------------------------------
# rpart handles factors itself and needs no scaling
rec_tree <- recipe(target ~ ., data = train)

mod_tree <- decision_tree(cost_complexity = tune(), tree_depth = tune(),
                          min_n = tune()) |>
  set_engine("rpart") |> set_mode("classification")

wf_tree <- workflow() |> add_recipe(rec_tree) |> add_model(mod_tree)

# same searched values as primary_tumor/models.R (96 settings)
grid_tree <- grid_regular(cost_complexity(range = c(-4, -1)),
                          tree_depth(range = c(3L, 17L)),
                          min_n(range = c(5L, 40L)),
                          levels = c(4, 8, 3))

t <- system.time(
  res_tree <- tune_grid(wf_tree, resamples = folds, grid = grid_tree,
                        metrics = metrics_set, control = ctrl))
runtimes <- add_time(runtimes, "Decision tree", "CV tuning (96 settings x 5 folds)", t)

write_csv(collect_metrics(res_tree), file.path(results_dir, "venue_tree_cv.csv"))
autoplot(res_tree, metric = select_metric)
ggsave(file.path(results_dir, "venue_tree_params.png"), width = 8, height = 5)

best_tree  <- select_1se(res_tree, select_metric, tree_depth)   # shallower = simpler
final_tree <- finalize_workflow(wf_tree, best_tree)
t <- system.time(last_tree <- last_fit(final_tree, split, metrics = metrics_set))
runtimes <- add_time(runtimes, "Decision tree", "final fit + holdout prediction", t)

tree_summary <- cv_vs_holdout(res_tree, best_tree, last_tree, "Decision tree")
print(tree_summary)
table(True = test$target, Predicted = collect_predictions(last_tree)$.pred_class)


# ---------------------------------------------------------------
# 6. Naive Bayes / TAN (bnclassify) - needs discrete features
# ---------------------------------------------------------------
# Numeric columns are cut into (at most) 10 bins at the training-set deciles.
# Many count columns are mostly 0, so duplicate cut points are removed;
# outer bins are open (-Inf, Inf) so new values in other data still fit.
num_cols <- names(train)[sapply(train, is.numeric)]
cuts <- lapply(train[num_cols], function(x) {
  b <- unique(quantile(x, probs = seq(0.1, 0.9, 0.1), names = FALSE))
  c(-Inf, b, Inf)
})
discretize <- function(df) {
  for (col in num_cols) {
    df[[col]] <- cut(df[[col]], breaks = cuts[[col]], include.lowest = TRUE)
  }
  as.data.frame(df)
}
dis_train  <- discretize(train)
dis_test   <- discretize(test)
dis_kaggle <- discretize(kaggle)

# TAN; if it fails, plain Naive Bayes
bn_struct <- try(tan_cl("target", dis_train), silent = TRUE)
if (inherits(bn_struct, "try-error")) bn_struct <- nb("target", dis_train)

bn_metrics <- function(model, data) {
  pr   <- predict(model, data, prob = TRUE)
  pred <- predict(model, data, prob = FALSE)
  ev   <- data.frame(target = data$target, .pred_class = pred, pr)
  bind_rows(
    yardstick::accuracy(ev, truth = target, estimate = .pred_class),
    f_meas(ev, truth = target, estimate = .pred_class),
    f1_macro(ev, truth = target, estimate = .pred_class),
    bal_accuracy2(ev, truth = target, estimate = .pred_class),
    roc_auc(ev, truth = target, !!!syms(names(ev)[-c(1, 2)]))
  )
}

smooth_values <- c(0.01, 0.1, 0.5, 1, 2, 5)
t <- system.time({
  bn_cv <- list()
  for (s in smooth_values) {
    for (j in seq_len(nrow(folds))) {
      in_fold <- folds$splits[[j]]$in_id
      fit_j   <- lp(bn_struct, dis_train[in_fold, ], smooth = s)
      bn_cv[[length(bn_cv) + 1]] <-
        bn_metrics(fit_j, dis_train[-in_fold, ]) %>% mutate(smooth = s, fold = j)
    }
  }
  bn_cv <- bind_rows(bn_cv) %>% group_by(smooth, .metric) %>%
    summarise(mean = mean(.estimate), std_err = sd(.estimate) / sqrt(n()),
              .groups = "drop")
})
runtimes <- add_time(runtimes, "Naive Bayes/TAN",
                     paste0("CV tuning (", length(smooth_values), " settings x 5 folds)"), t)
write_csv(bn_cv, file.path(results_dir, "venue_bn_cv.csv"))

best_smooth <- bn_cv %>% filter(.metric == select_metric) %>%
  slice_max(mean, n = 1, with_ties = FALSE) %>% pull(smooth)

t <- system.time({
  final_bn   <- lp(bn_struct, dis_train, smooth = best_smooth)
  bn_holdout <- bn_metrics(final_bn, dis_test)
})
runtimes <- add_time(runtimes, "Naive Bayes/TAN", "final fit + holdout prediction", t)

bn_summary <- bn_cv %>% filter(smooth == best_smooth) %>%
  select(.metric, cv_mean = mean, cv_std_err = std_err) %>%
  left_join(bn_holdout %>% select(.metric, holdout = .estimate), by = ".metric") %>%
  mutate(classifier = "Naive Bayes/TAN")
print(bn_summary)
table(True = dis_test$target, Predicted = predict(final_bn, dis_test))


# ---------------------------------------------------------------
# 7. Summary tables (CV vs. holdout, runtime)
# ---------------------------------------------------------------
summary_all <- bind_rows(knn_summary, tree_summary, bn_summary) %>%
  select(classifier, .metric, cv_mean, cv_std_err, holdout)
print(summary_all, n = Inf)
write_csv(summary_all, file.path(results_dir, "venue_summary_cv_vs_holdout.csv"))
write_csv(runtimes,    file.path(results_dir, "venue_runtimes.csv"))

best_settings <- list(knn = best_knn, tree = best_tree, bn_smooth = best_smooth)
print(best_settings)

# save the main objects, so the report script can load them without re-running
# (grid-search result + final model per classifier, as agreed in the group)
saveRDS(res_knn,       file.path(results_dir, "venue_knn_grid.rds"))
saveRDS(last_knn,      file.path(results_dir, "venue_knn_final.rds"))
saveRDS(res_tree,      file.path(results_dir, "venue_tree_grid.rds"))
saveRDS(last_tree,     file.path(results_dir, "venue_tree_final.rds"))
saveRDS(bn_cv,         file.path(results_dir, "venue_bn_grid.rds"))
saveRDS(final_bn,      file.path(results_dir, "venue_bn_final.rds"))
saveRDS(knn_scaling,   file.path(results_dir, "venue_knn_scaling.rds"))
saveRDS(summary_all,   file.path(results_dir, "venue_summary.rds"))
saveRDS(runtimes,      file.path(results_dir, "venue_runtimes.rds"))
saveRDS(best_settings, file.path(results_dir, "venue_best_settings.rds"))


# ---------------------------------------------------------------
# 8. Kaggle submissions: refit on ALL labelled data, predict test file
# ---------------------------------------------------------------
write_submission <- function(pred, file) {
  write_csv(tibble(ID = kaggle_ids, class = pred), file.path(results_dir, file))
}

fit_full <- fit(final_knn, data = venue)
write_submission(predict(fit_full, kaggle)$.pred_class, "submission_knn.csv")

fit_full <- fit(final_tree, data = venue)
write_submission(predict(fit_full, kaggle)$.pred_class, "submission_tree.csv")

# Naive Bayes: keep the cut points from the training part on purpose,
# so the model uses the same bins it was tuned with
dis_all <- discretize(venue)
fit_full <- lp(bn_struct, dis_all, smooth = best_smooth)
write_submission(predict(fit_full, dis_kaggle), "submission_bn.csv")

sessionInfo()   # documents package versions (reproducibility requirement)
