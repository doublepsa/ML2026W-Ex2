# Human Activity Recognition (HAR) - tidymodels workflow (v2)
# Adopted team decisions:
#  - selection metric: macro F1 (f_meas) for the Kaggle datasets (lecture convention)
#  - decision tree tuned with tune_race_anova (race ANOVA) for speed; kNN keeps a
#    small explicit grid (already fast enough after PCA removal)
#  - one ggplot per model: hyperparameter on x, metric on y (no autoplot)
#  - runtimes saved per step; save_pred/save_workflow FALSE
#  - all results saved as CSV (nothing re-run twice)

# libraries
library(readr)
library(dplyr)
library(magrittr)
library(scales)
library(tidymodels)
library(forcats)
library(ggplot2)
library(bnclassify)

# optional parallel tuning for the bigger datasets:
# library(doParallel); registerDoParallel(cores = parallel::detectCores() - 1)

# loading (ARFF: 561 numeric features V1..V561, class 1..6)
harData <- read_csv("C:/Users/admin/Downloads/ml/dataset_1478.arff", skip = 566, col_names = FALSE)
colnames(harData) <- c(paste0("V", 1:561), "target")
harData %<>% mutate(target = factor(target))

# sanity check on structure
table(harData$target)
summary(harData[, 1:5])
sum(is.na(harData)) # all predictors numeric, bounded in [-1,1], no NAs

activity_names <- c("walking", "walking_upstairs", "walking_downstairs",
                    "sitting", "standing", "laying")
harData %<>% mutate(target = factor(target, labels = activity_names))
table(harData$target)

# results & runtimes
results_dir <- "Exercise 2b"
dir.create(results_dir, showWarnings = FALSE)
# HAR is one of the two Kaggle datasets -> select by macro F1 (team decision)
select_metric <- "f_meas"

runtimes <- tibble(classifier = character(), step = character(), seconds = numeric())
add_time <- function(rt, classifier, step, t) {
  bind_rows(rt, tibble(classifier = classifier, step = step, seconds = t[["elapsed"]]))
}

# 5-fold CV and metrics
set.seed(42)
split <- initial_split(harData, strata = target, prop = 0.8)
train <- training(split); test <- testing(split)
folds <- vfold_cv(train, v = 5, strata = target)

bal_accuracy2 <- metric_tweak("bal_accuracy2", bal_accuracy,
                              estimator = "macro_weighted")
metrics_bin <- metric_set(
  yardstick::roc_auc,
  yardstick::accuracy,
  yardstick::f_meas,   # macro F1 - the selection metric
  bal_accuracy2
)

cv_vs_holdout <- function(res, best, last, name) {
  cv <- collect_metrics(res) |>
    filter(.config == best$.config) |>
    select(.metric, cv_mean = mean, cv_std_err = std_err)
  ho <- collect_metrics(last) |> select(.metric, holdout = .estimate)
  left_join(cv, ho, by = ".metric") |> mutate(classifier = name)
}

# simple per-parameter plot: one line, no autoplot
param_plot <- function(cv_metrics, x_var, title, fname) {
  p <- cv_metrics |>
    filter(.metric == select_metric) |>
    ggplot(aes(x = .data[[x_var]], y = mean)) +
    geom_line() + geom_point() +
    labs(x = x_var, y = paste0("5-fold CV macro F1"), title = title)
  ggsave(file.path(results_dir, fname), plot = p, width = 7, height = 4)
  print(p)
}

#### kNN ####
# FINAL preprocessing: no PCA (experiment below shows it hurt).
# kknn standardises internally, so zv + normalize is all we keep.
rec_knn <- recipe(target ~ ., data = train) |>
  step_zv(all_numeric_predictors()) |>
  step_normalize(all_numeric_predictors())

mod_knn <- nearest_neighbor(
  mode = "classification",
  neighbors = tune(), weight_func = tune(), dist_power = tune()
) |> set_engine("kknn")

wf_knn <- workflow() |> add_recipe(rec_knn) |> add_model(mod_knn)

# small explicit grid: kNN on 561 dims is slow, so few settings on purpose
tiny_grid <- tidyr::crossing(
  neighbors = c(1, 3, 5, 7, 9, 11, 15, 21),
  weight_func = "triangular",
  dist_power = 1
)

options(tidymodels.dark = TRUE)
ctrl <- tune::control_grid(save_pred = FALSE, save_workflow = FALSE, verbose = TRUE)

t <- system.time(
  res_knn <- tune_grid(
    wf_knn, resamples = folds, grid = tiny_grid,
    metrics = metrics_bin, control = ctrl
  )
)
runtimes <- add_time(runtimes, "kNN", "CV tuning (8 settings x 5 folds)", t)
knn_cv <- collect_metrics(res_knn)
write_csv(knn_cv, file.path(results_dir, "har_knn_cv.csv"))
param_plot(knn_cv, "neighbors", "HAR kNN - macro F1 vs k", "har_knn_params.png")

# one-SE rule: simplest (smallest k) within noise of the best
best_knn <- select_by_one_std_err(res_knn, metric = select_metric, desc(neighbors))
print(best_knn)

# ---- PCA experiment: does dimensionality reduction help kNN? ----
# Both recipes defined explicitly; plain class::knn on identical folds.
rec_knn_pca <- recipe(target ~ ., data = train) |>
  step_zv(all_numeric_predictors()) |>
  step_normalize(all_numeric_predictors()) |>
  step_pca(all_numeric_predictors(), threshold = 0.90)

rec_knn_nopca <- recipe(target ~ ., data = train) |>
  step_zv(all_numeric_predictors()) |>
  step_normalize(all_numeric_predictors()) # same, but NO PCA

macro_f1 <- function(truth, pred) {
  f1 <- sapply(levels(truth), function(k) {
    tp <- sum(pred == k & truth == k)
    prec <- tp / max(sum(pred == k), 1); rec <- tp / max(sum(truth == k), 1)
    if (prec + rec == 0) 0 else 2 * prec * rec / (prec + rec)
  })
  mean(f1)
}

plain_knn_cv <- function(rec, label, k_values = c(1, 5, 11, 21)) {
  out <- list()
  for (j in seq_len(nrow(folds))) {
    fold_train <- analysis(folds$splits[[j]])
    fold_val <- assessment(folds$splits[[j]])
    p <- prep(rec, training = fold_train)
    xtr <- bake(p, fold_train); xva <- bake(p, fold_val)
    Xtr <- as.matrix(select(xtr, -target)); Xva <- as.matrix(select(xva, -target))
    for (k in k_values) {
      pred <- class::knn(Xtr, Xva, cl = xtr$target, k = k)
      out[[length(out) + 1]] <- tibble(
        preprocessing = label, neighbors = k, fold = j,
        accuracy = mean(pred == xva$target),
        macro_f1 = macro_f1(xva$target, pred))
    }
  }
  bind_rows(out)
}

set.seed(42)
t <- system.time(knn_pca_exp <- bind_rows(
  plain_knn_cv(rec_knn_pca, "PCA (90% var)"),
  plain_knn_cv(rec_knn_nopca, "no PCA")
))
runtimes <- add_time(runtimes, "kNN (class::knn)", "PCA experiment, 2 x 4 k x 5 folds", t)

knn_pca <- knn_pca_exp |>
  tidyr::pivot_longer(c(accuracy, macro_f1), names_to = "metric") |>
  group_by(preprocessing, neighbors, metric) |>
  summarise(mean = mean(value), std_err = sd(value) / sqrt(n()), .groups = "drop")
print(knn_pca, n = Inf)
write_csv(knn_pca, file.path(results_dir, "har_knn_pca_experiment.csv"))

p_pca <- ggplot(knn_pca, aes(neighbors, mean, colour = preprocessing)) +
  geom_line() + geom_point() + facet_wrap(~ metric) +
  labs(x = "k (neighbours)", y = "5-fold CV mean",
       title = "HAR - plain kNN with and without PCA")
ggsave(file.path(results_dir, "har_knn_pca_experiment.png"), plot = p_pca, width = 8, height = 4)

final_knn <- finalize_workflow(wf_knn, best_knn)
t <- system.time(last_knn <- last_fit(final_knn, split, metrics = metrics_bin))
runtimes <- add_time(runtimes, "kNN", "final fit + holdout prediction", t)

knn_summary <- cv_vs_holdout(res_knn, best_knn, last_knn, "kNN (no PCA)")
print(knn_summary)
write_csv(knn_summary, file.path(results_dir, "har_knn_cv_vs_holdout.csv"))
table(True = test$target, Predicted = collect_predictions(last_knn)$.pred_class)

#### Decision Tree ####
# trees need no scaling/PCA -> raw features keep interpretability.
# Race ANOVA: bad settings are dropped after the early folds -> much faster
# on 561 features; fair because every surviving setting is compared on folds.
rec_tree <- recipe(target ~ ., data = train) |>
  step_zv(all_numeric_predictors())

mod_tree <- decision_tree(
  cost_complexity = tune(),
  tree_depth = tune(),
  min_n = tune()
) |>
  set_engine("rpart") |>
  set_mode("classification")

wf_tree <- workflow() |> add_recipe(rec_tree) |> add_model(mod_tree)

race_grid <- grid_race_anova(
  cost_complexity(range = c(-4, 0)),
  tree_depth(range = c(3L, 17L)),
  min_n(range = c(5L, 40L)),
  size = 60 # candidate pool; race prunes during tuning
)

t <- system.time(
  res_tree <- tune_race_anova(
    wf_tree, resamples = folds, grid = race_grid,
    metrics = metrics_bin, control = ctrl
  )
)
runtimes <- add_time(runtimes, "Decision tree", "CV tuning (race ANOVA, pool 60)", t)
tree_cv <- collect_metrics(res_tree)
write_csv(tree_cv, file.path(results_dir, "har_tree_cv.csv"))
param_plot(tree_cv, "tree_depth", "HAR decision tree - macro F1 vs depth",
           "har_tree_params.png")

best_tree <- select_by_one_std_err(res_tree, metric = select_metric, tree_depth)
print(best_tree)
final_tree <- finalize_workflow(wf_tree, best_tree)

t <- system.time(last_tree <- last_fit(final_tree, split, metrics = metrics_bin))
runtimes <- add_time(runtimes, "Decision tree", "final fit + holdout prediction", t)

tree_summary <- cv_vs_holdout(res_tree, best_tree, last_tree, "Decision tree")
print(tree_summary)
write_csv(tree_summary, file.path(results_dir, "har_tree_cv_vs_holdout.csv"))
table(True = test$target, Predicted = collect_predictions(last_tree)$.pred_class)

#### Naive Bayes / TAN ####
# bnclassify needs discrete predictors -> discretize to 10 bins, then train BN
rec_bn <- recipe(target ~ ., data = train) |>
  step_zv(all_numeric_predictors()) |>
  step_discretize(all_numeric_predictors(), num_breaks = 10)
prep_bn <- prep(rec_bn, training = train)
dis_train <- bake(prep_bn, train) |> as.data.frame() |> lapply(factor) |> as.data.frame()

smooth_values <- c(0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5, 10)
results <- list()

# TAN; falls back to plain NB if structure learning fails/is too slow
bn_model <- try(tan_cl("target", dis_train), silent = TRUE)
if (inherits(bn_model, "try-error")) bn_model <- nb("target", dis_train)

t <- system.time({
  for (i in seq_along(smooth_values)) {
    partial_results <- list()
    for (j in seq_len(nrow(folds))) {
      in_fold <- folds$splits[[j]]$in_id
      df <- dis_train[in_fold, ]
      val <- dis_train[-in_fold, ]
      bn_fit <- lp(bn_model, df, smooth = smooth_values[i])
      pr <- predict(bn_fit, val, prob = TRUE)
      pred <- predict(bn_fit, val, prob = FALSE)
      cv_eval <- data.frame(target = val$target, .pred_class = pred, pr)
      
      partial_results[[j]] <- bind_rows(
        yardstick::accuracy(cv_eval, truth = target, estimate = .pred_class),
        f_meas(cv_eval, truth = target, estimate = .pred_class),
        bal_accuracy2(cv_eval, truth = target, estimate = .pred_class),
        roc_auc(cv_eval, truth = target, !!!syms(names(cv_eval[-c(1, 2)])))
      )
      partial_results[[j]] %<>% mutate(fold = j)
    }
    partial_df <- bind_rows(!!!partial_results)
    results[[i]] <- partial_df |> group_by(.metric) |>
      summarise(std_err = sd(.estimate) / sqrt(n()),
                .estimate = mean(.estimate)) |>
      mutate(smooth = smooth_values[i])
  }
  metrics_bn <- bind_rows(!!!results)
})
runtimes <- add_time(runtimes, "Naive Bayes/TAN",
                     paste0("CV tuning (", length(smooth_values), " smoothings x 5 folds)"), t)
write_csv(metrics_bn, file.path(results_dir, "har_bn_cv.csv"))
param_plot(metrics_bn, "smooth", "HAR TAN/NB - macro F1 vs smoothing",
           "har_bn_params.png")

best_smooth <- metrics_bn |> filter(.metric == select_metric) |>
  slice_max(.estimate, n = 1) |> pull(smooth)
print(best_smooth)

dis_test <- bake(prep_bn, test) |> as.data.frame()
for (v in names(dis_train)) dis_test[[v]] <- factor(dis_test[[v]], levels = levels(dis_train[[v]]))

t <- system.time({
  final_bn <- lp(bn_model, dis_train, smooth = best_smooth)
  pr <- predict(final_bn, dis_test, prob = TRUE)
  pred <- predict(final_bn, dis_test, prob = FALSE)
})
runtimes <- add_time(runtimes, "Naive Bayes/TAN", "final fit + holdout prediction", t)

bn_eval <- data.frame(target = test$target, .pred_class = pred, pr)
bn_metrics <- bind_rows(
  yardstick::accuracy(bn_eval, truth = target, estimate = .pred_class),
  f_meas(bn_eval, truth = target, estimate = .pred_class),
  bal_accuracy2(bn_eval, truth = target, estimate = .pred_class),
  roc_auc(bn_eval, truth = target, !!!syms(names(bn_eval[-c(1, 2)])))
)
print(bn_metrics)
write_csv(bn_metrics, file.path(results_dir, "har_bn_test_metrics.csv"))
table(True = test$target, Predicted = pred)

# summary: CV vs holdout + runtimes
bn_summary <- metrics_bn |> filter(smooth == best_smooth) |>
  select(.metric, cv_mean = .estimate, cv_std_err = std_err) |>
  left_join(bn_metrics |> select(.metric, holdout = .estimate), by = ".metric") |>
  mutate(classifier = "Naive Bayes/TAN")

summary_all <- bind_rows(knn_summary, tree_summary, bn_summary)
print(summary_all, n = Inf)
write_csv(summary_all, file.path(results_dir, "har_summary_cv_vs_holdout.csv"))
write_csv(runtimes, file.path(results_dir, "har_runtimes.csv"))