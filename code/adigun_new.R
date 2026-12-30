#libraries
library(tidymodels)
library(tune)
library(readr)
library(magrittr)
library(scales)
library(forcats)
library(themis)
library(discrim)
library(ggplot2) 
library(naivebayes)

#loading 
harData <- read_csv("C:/Users/admin/Downloads/ml/dataset_1478.arff", skip = 566, col_names = FALSE)
colnames(harData) <- c(paste0("V", 1:561), "target")
harData %<>% mutate(target = factor(target))

activity_names <- c("walking", "walking_upstairs", "walking_downstairs",
                    "sitting", "standing", "laying")
harData %<>% mutate(target = factor(target, labels = activity_names))

#sanity checks
table(harData$target)
summary(harData[, 1:5])
sum(is.na(harData)) # all predictors numeric, bounded in [-1,1], no NAs

#5-fold CV and metrics
results_dir <- "results"
dir.create(results_dir, showWarnings = FALSE)

set.seed(42)
split <- initial_split(harData, strata = target, prop = 0.8)
train <- training(split); test <- testing(split)
folds <- vfold_cv(train, v = 5, strata = target)

bal_accuracy2 <- metric_tweak("bal_accuracy2", bal_accuracy, estimator = "macro_weighted")

# --- macro-F1 exactly as Kaggle computes it (same block as venue/municipality) ---
# yardstick's f_meas DROPS classes that are never predicted and averages over the
# rest; our f1_macro counts such classes as F1 = 0, like the competition does.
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

metrics_bin <- metric_set(
  roc_auc,
  accuracy,
  f_meas,
  bal_accuracy2,
  f1_macro 
)
select_metric <- "f1_macro"

# sanity check: predicting only one class must score low (~1/6 here)
toy <- tibble(truth = factor(c(1, 2, 3, 4, 5, 6)),
              pred = factor(rep(1, 6)))
print(f1_macro(toy, truth, pred))

runtimes <- tibble(classifier = character(), step = character(), seconds = numeric())
add_time <- function(rt, classifier, step, t) {
  bind_rows(rt, tibble(classifier = classifier, step = step, seconds = t[["elapsed"]]))
}

holdoutVsCV <- function(dataset, classifier, holdout, cv){
  aux <- holdout |> collect_metrics() |> mutate(configuration = "Holdout", .before=1)
  aux2 <- cv |> collect_metrics() |> mutate(configuration = "CV", .before=1)
  aux %<>% rbind(aux2)
  cbind(dataset, classifier, aux[c(1:4,6)])
}

# one-SE rule written explicitly (same logic as in models.R)
one_se_select <- function(res, param, metric = select_metric) {
  best_tbl <- collect_metrics(res) |> filter(.metric == metric)
  top_row <- best_tbl |> slice_max(mean, n = 1)
  cutoff <- top_row$mean - top_row$std_err
  best_tbl |>
    filter(mean >= cutoff) |>
    arrange(.data[[param]], desc(mean)) |>
    slice(1)
}

options(tidymodels.dark = TRUE)
ctrl <- control_grid(save_pred = F, save_workflow = F, verbose = TRUE)

####kNN####
# numeric predictors: zv + scaling (no dummy/novel needed); scaling is kept because
# the PCA/scaling experiment below shows it helps kNN

rec_knn <- recipe(target ~ ., data = train) |>
  step_zv(all_numeric_predictors()) |>
  step_normalize(all_numeric_predictors())

# same recipe without scaling, to check whether scaling improves the results
rec_knn_unscaled <- recipe(target ~ ., data = train) |>
  step_zv(all_numeric_predictors())

mod_knn <- nearest_neighbor(
  mode = "classification",
  neighbors = tune(), weight_func = tune(), dist_power = tune()
) |> set_engine("kknn")

wf_knn <- workflow() |> add_recipe(rec_knn) |> add_model(mod_knn)
wf_knn_unscaled <- workflow() |> add_recipe(rec_knn_unscaled) |> add_model(mod_knn)

# reduced grid: the full 96-setting grid of models.R would take hours on 561
# dims, so weight_func/dist_power are fixed to the most common choice and only
# k is searched (same searched k values as all other datasets)
grid_knn <- tidyr::crossing(
  neighbors = c(1, 3, 5, 7, 9, 11, 15, 21),
  weight_func = "triangular",
  dist_power = 1
)

t <- system.time({
  res_knn <- tune_grid(wf_knn, resamples = folds, grid = grid_knn,
                       metrics = metrics_bin, control = ctrl)
})
runtimes <- add_time(runtimes, "kNN", "CV tuning (8 settings x 5 folds)", t)

# save the CV tuning results and parameter plot
knn_cv <- collect_metrics(res_knn)
write_csv(knn_cv, file.path(results_dir, "har_knn_cv.csv"))

p_knn <- autoplot(res_knn, metric = select_metric) +
  labs(title = "HAR kNN - tuning results")
ggsave(file.path(results_dir, "har_knn_params.png"), plot = p_knn, width = 7, height = 4)
print(p_knn)

print(show_best(res_knn, metric = select_metric, n = 20))

# scaling check: same grid without normalization
t <- system.time({
  res_knn_unscaled <- tune_grid(wf_knn_unscaled, resamples = folds, grid = grid_knn,
                                metrics = metrics_bin, control = ctrl)
})
runtimes <- add_time(runtimes, "kNN", "unscaled CV tuning (8 settings x 5 folds)", t)

knn_scaling <- bind_rows(
  collect_metrics(res_knn) |> mutate(preprocessing = "scaled"),
  collect_metrics(res_knn_unscaled) |> mutate(preprocessing = "unscaled")
)
write_csv(knn_scaling, file.path(results_dir, "har_knn_scaling_experiment.csv"))

selected_knn <- one_se_select(res_knn, "neighbors")
selected_knn

wf_final <- finalize_workflow(wf_knn, selected_knn)

# with vs without oversampling (kept for uniformity with models.R, even though
# HAR classes are roughly balanced)
rec_knn_with_upsample <- recipe(target ~ ., data = train) |>
  step_zv(all_numeric_predictors()) |>
  step_normalize(all_numeric_predictors()) |>
  step_upsample(target, over_ratio = 1)

res_knn_with_upsample <- fit_resamples(
  finalize_workflow(wf_knn, selected_knn) |>
    update_recipe(rec_knn_with_upsample) |> finalize_workflow(selected_knn),
  resamples = folds, metrics = metrics_bin
)

preprocess_compared <- bind_rows(
  res_knn_with_upsample |> collect_metrics() |> mutate(configuration = "With oversampling", .before = 1),
  collect_metrics(res_knn) |> mutate(configuration = "Without oversampling", .before = 1)
) |>
  select(configuration, .metric, .estimator, mean, std_err) |>
  mutate(dataset = "har", classifier = "kNN", .before = 1)

# CV vs holdout
t_cv <- system.time({
  res_cv <- fit_resamples(wf_final, resamples = folds, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "kNN", "CV (one model)", t_cv)

set.seed(123)
val_split <- mc_cv(train, prop = 0.80, strata = target, times=1)
t_holdout <- system.time({
  res_ho <- fit_resamples(wf_final, resamples = val_split, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "kNN", "Holdout (one model)", t_holdout)
hoVsCV <- holdoutVsCV("har", "kNN", res_ho, res_cv)
write_csv(hoVsCV, file.path(results_dir, "har_cv_vs_holdout.csv"))

# final model + test prediction (timed)
t <- system.time(lf <- last_fit(wf_final, split, metrics = metrics_bin))
runtimes <- add_time(runtimes, "kNN", "final fit + test prediction", t)
write_csv(runtimes, file.path(results_dir, "har_runtimes.csv"))

#confusion matrix
table(True= test$target, Predicted= collect_predictions(lf)$.pred_class)

knn_metrics <- collect_metrics(lf)
print(knn_metrics)
write_csv(knn_metrics, file.path(results_dir, "har_knn_test_metrics.csv"))

####Decision Tree####
# trees need no scaling -> raw features keep interpretability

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

grid_tree <- grid_regular(
  cost_complexity(range = c(-4, -1)),
  tree_depth(range = c(3L, 17L)),
  min_n(range = c(5L, 40L)),
  levels = c(4, 8, 3)
)

t <- system.time({
  res_tree <- tune_grid(wf_tree, resamples = folds, grid = grid_tree,
                        metrics = metrics_bin, control = ctrl)
})
runtimes <- add_time(runtimes, "Decision Tree", "CV tuning (96 settings x 5 folds)", t)

# save the CV tuning results and parameter plot
tree_cv <- collect_metrics(res_tree)
write_csv(tree_cv, file.path(results_dir, "har_tree_cv.csv"))

p_tree <- autoplot(res_tree, metric = select_metric) +
  labs(title = "HAR decision tree - tuning results")
ggsave(file.path(results_dir, "har_tree_params.png"), plot = p_tree, width = 8, height = 5)
print(p_tree)

print(show_best(res_tree, metric = select_metric, n = 20))

selected_tree <- one_se_select(res_tree, "tree_depth")
selected_tree

wf_final <- finalize_workflow(wf_tree, selected_tree)

# with vs without oversampling
rec_tree_with_upsample <- recipe(target ~ ., data = train) |>
  step_zv(all_numeric_predictors()) |>
  step_upsample(target, over_ratio = 1)

res_tree_with_upsample <- fit_resamples(
  finalize_workflow(wf_tree, selected_tree) |>
    update_recipe(rec_tree_with_upsample) |> finalize_workflow(selected_tree),
  resamples = folds, metrics = metrics_bin
)

preprocess_compared2 <- bind_rows(
  res_tree_with_upsample |> collect_metrics() |> mutate(configuration = "With oversampling", .before = 1),
  collect_metrics(res_tree) |> mutate(configuration = "Without oversampling", .before = 1)
) |>
  select(configuration, .metric, .estimator, mean, std_err) |>
  mutate(dataset = "har", classifier = "Decision Tree", .before = 1)

preprocess_compared %<>% bind_rows(preprocess_compared2)

# CV vs holdout
t_cv <- system.time({
  res_cv <- fit_resamples(wf_final, resamples = folds, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "Decision Tree", "CV (one model)", t_cv)

set.seed(123)
val_split <- mc_cv(train, prop = 0.80, strata = target, times=1)
t_holdout <- system.time({
  res_ho <- fit_resamples(wf_final, resamples = val_split, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "Decision Tree", "Holdout (one model)", t_holdout)
hoVsCV2 <- holdoutVsCV("har", "Decision Tree", res_ho, res_cv)
hoVsCV %<>% bind_rows(hoVsCV2)
write_csv(hoVsCV, file.path(results_dir, "har_cv_vs_holdout.csv"))

# final model + test prediction (timed)
t <- system.time(last_tree <- last_fit(wf_final, split, metrics = metrics_bin))
runtimes <- add_time(runtimes, "Decision Tree", "final fit + test prediction", t)
tree_metrics <- collect_metrics(last_tree)
print(tree_metrics)
write_csv(tree_metrics, file.path(results_dir, "har_tree_test_metrics.csv"))

#confusion matrix
table(True= test$target, Predicted= collect_predictions(last_tree)$.pred_class)

# save runtimes + oversampling table immediately (so a later crash never loses them)
write_csv(runtimes, file.path(results_dir, "har_runtimes.csv"))
write_csv(preprocess_compared, file.path(results_dir, "har_with_vs_without_oversampling.csv"))

####Naive Bayes####
# HAR predictors are numeric with no NAs -> no imputation/novel/dummy steps needed.
# parsnip naive_Bayes with the Laplace correction tuned (same 8 values as the
# primary-tumor NB code); upsampling kept for uniformity even though HAR is balanced.

rec_nb <- recipe(target ~ ., data = train) |>
  step_zv(all_predictors()) |>
  step_upsample(target, over_ratio = 1)

mod_nb <- naive_Bayes(Laplace = tune()) |>
  set_engine("naivebayes") |>
  set_mode("classification")

wf_nb <- workflow() |> add_recipe(rec_nb) |> add_model(mod_nb)

grid_nb <- tidyr::crossing(Laplace = c(0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5, 10))

t <- system.time(
  res_nb <- tune_grid(wf_nb, resamples = folds, grid = grid_nb,
                      metrics = metrics_bin, control = ctrl)
)
runtimes <- add_time(runtimes, "Naive Bayes", "CV tuning (8 settings x 5 folds)", t)

# save immediately: CV results + parameter plot
nb_cv <- collect_metrics(res_nb)
write_csv(nb_cv, file.path(results_dir, "har_nb_cv.csv"))

p_nb <- autoplot(res_nb, metric = select_metric) +
  labs(title = "HAR Naive Bayes - Laplace tuning")
ggsave(file.path(results_dir, "har_nb_params.png"), plot = p_nb, width = 7, height = 4)
print(p_nb)

print(show_best(res_nb, metric = select_metric, n = 20))

# 1-SE rule (manual, like the primary-tumor code): among settings within 1 SE
# of the best mean take the largest Laplace (smoother = simpler), ties -> higher mean
best_tbl <- nb_cv |> filter(.metric == select_metric)
top_row <- best_tbl |> slice_max(mean, n = 1)
cutoff <- top_row$mean - top_row$std_err

selected_nb <- best_tbl |>
  filter(mean >= cutoff) |>
  arrange(desc(Laplace), desc(mean)) |>
  slice(1)
selected_nb

wf_nb_final <- finalize_workflow(wf_nb, selected_nb)

# with vs without oversampling
rec_nb_no_upsample <- recipe(target ~ ., data = train) |>
  step_zv(all_predictors())

res_nb_no_upsample <- fit_resamples(
  finalize_workflow(wf_nb, selected_nb) |> update_recipe(rec_nb_no_upsample),
  resamples = folds, metrics = metrics_bin
)

preprocess_compared_nb <- bind_rows(
  res_nb |> collect_metrics() |> mutate(configuration = "With oversampling", .before = 1),
  res_nb_no_upsample |> collect_metrics() |> mutate(configuration = "Without oversampling", .before = 1)
) |>
  select(configuration, .metric, .estimator, mean, std_err) |>
  mutate(dataset = "har", classifier = "Naive Bayes", .before = 1)

preprocess_compared %<>% bind_rows(preprocess_compared_nb)
write_csv(preprocess_compared, file.path(results_dir, "har_with_vs_without_oversampling.csv"))

# CV vs holdout
t_cv <- system.time({
  res_cv <- fit_resamples(wf_nb_final, resamples = folds, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "Naive Bayes", "CV (one model)", t_cv)

set.seed(123)
val_split <- mc_cv(train, prop = 0.80, strata = target, times=1)
t_holdout <- system.time({
  res_ho <- fit_resamples(wf_nb_final, resamples = val_split, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "Naive Bayes", "Holdout (one model)", t_holdout)
hoVsCV3 <- holdoutVsCV("har", "Naive Bayes", res_ho, res_cv)
hoVsCV %<>% bind_rows(hoVsCV3)
write_csv(hoVsCV, file.path(results_dir, "har_cv_vs_holdout.csv"))

# final model + test prediction (timed, saved immediately)
t <- system.time(last_nb <- last_fit(wf_nb_final, split, metrics = metrics_bin))
runtimes <- add_time(runtimes, "Naive Bayes", "final fit + test prediction", t)

nb_metrics <- collect_metrics(last_nb)
print(nb_metrics)
write_csv(nb_metrics, file.path(results_dir, "har_nb_test_metrics.csv"))
write_csv(runtimes, file.path(results_dir, "har_runtimes.csv"))

#confusion matrix
table(True= test$target, Predicted= collect_predictions(last_nb)$.pred_class)

# summary tables
hoVsCV_all <- hoVsCV
write_csv(hoVsCV_all, file.path(results_dir, "har_cv_vs_holdout.csv"))
write_csv(preprocess_compared, file.path(results_dir, "har_with_vs_without_oversampling.csv"))
write_csv(runtimes, file.path(results_dir, "har_runtimes.csv"))

# save the main objects, so the report script can load them without re-running
saveRDS(res_knn, file.path(results_dir, "har_knn_grid.rds"))
saveRDS(lf, file.path(results_dir, "har_knn_final.rds"))
saveRDS(res_tree, file.path(results_dir, "har_tree_grid.rds"))
saveRDS(last_tree, file.path(results_dir, "har_tree_final.rds"))
saveRDS(knn_scaling, file.path(results_dir, "har_knn_scaling.rds"))
saveRDS(hoVsCV_all, file.path(results_dir, "har_cv_vs_holdout.rds"))
saveRDS(preprocess_compared, file.path(results_dir, "har_oversampling.rds"))
saveRDS(runtimes, file.path(results_dir, "har_runtimes.rds"))
saveRDS(res_nb, file.path(results_dir, "har_nb_grid.rds"))
saveRDS(last_nb, file.path(results_dir, "har_nb_final.rds"))
saveRDS(nb_metrics, file.path(results_dir, "har_nb_test_metrics.rds"))
saveRDS(list(knn = selected_knn, tree = selected_tree, nb = selected_nb),
        file.path(results_dir, "har_best_settings.rds"))