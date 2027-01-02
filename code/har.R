#IMPORTANT: Open inside the project, otherwise, the paths may not work properly

#libraries
library(tidymodels)
library(tune)
library(magrittr)
library(scales)
library(forcats)
library(themis)
library(discrim)
library(rpart.plot)
library(future)
library(readr)
#library(naivebayes)

#loading 
# The dataset comes already split into train and test -> read both and stack them
har_dir <- "data/har/UCI HAR Dataset/"
train <- cbind(read.table(file.path(har_dir, "train/X_train.txt")),
               read.table(file.path(har_dir, "train/y_train.txt")),
               read.table(file.path(har_dir, "train/subject_train.txt")))
test <- cbind(read.table(file.path(har_dir, "test/X_test.txt")),
              read.table(file.path(har_dir, "test/y_test.txt")),
              read.table(file.path(har_dir, "test/subject_test.txt")))

feature_names  <- read.table(file.path(har_dir, "features.txt"))[, 2]
features_unique <- make.unique(feature_names)
features_unique[562:563] <- c("target", "subject")
activity_names <- read.table(file.path(har_dir, "activity_labels.txt"))[, 2]

colnames(train) <- features_unique; colnames(test) <- features_unique

train %<>% mutate(target = factor(target))
test %<>% mutate(target = factor(target))

#sanity checks
table(train$target)
table(test$target)
summary(train[, 1:5])
summary(test[, 1:5])
sum(is.na(train)) 
sum(is.na(test)) # all predictors numeric, bounded in [-1,1], no NAs

#5-fold CV and metrics
results_dir <- "results/har/"

set.seed(42)
split <- make_splits(x = train, assessment = test)
folds <- group_vfold_cv(train, v = 5, group = subject)

bal_accuracy2 <- metric_tweak("bal_accuracy2", bal_accuracy, estimator = "macro_weighted")

# --- macro-F1 exactly as Kaggle computes it (same block as venue/municipality) ---
# yardstick's f_meas DROPS classes that are never predicted and averages over the
# rest; our f1_macro counts such classes as F1 = 0, like the competition does.

f1_macro <- function(data, truth, estimate, na_rm = TRUE, case_weights = NULL, ...) {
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
    class_metric_summarizer(name = "f1_macro", fn = f1_macro_vec, data = data,
                          truth = !!enquo(truth), estimate = !!enquo(estimate),
                          na_rm = na_rm, case_weights = !!rlang::enquo(case_weights))
}
f1_macro <- new_class_metric(f1_macro, direction = "maximize")

metrics_bin <- metric_set(
  roc_auc,
  accuracy,
  bal_accuracy2,
  f1_macro 
)
class_metrics <- metric_set(yardstick::accuracy, f1_macro, bal_accuracy2) 
select_metric <- "f1_macro"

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

# Compares model metrics with vs. without a specific preprocessing step.
#
# Parameters:
#   dataset       - Character. Name of the dataset (e.g., "primary_tumor").
#   classifier    - Character. Name of the model/algorithm (e.g., "kNN").
#   with          - tune_results / resample_results. Results WITH preprocessing.
#   without       - tune_results / resample_results. Results WITHOUT preprocessing.
#   model         - Tibble (e.g., from select_best()). First row contains the chosen
#                   hyperparameter values used to filter the grid-search object.
#   hp            - Integer (default 3). Number of leading columns in `model` that
#                   are hyperparameter names.
#   preprocessing - Character (default ""). Label appended to "With"/"Without".
#   default       - Character ("with", the default, or "without"). Which object holds 
#                   the full grid search to be filtered by `model` ("with" means `with` 
#                   is the grid search and `without` is the single-config run).
#
# Returns:
#   A tibble with columns: dataset, classifier, configuration, .metric,
#   .estimator, mean, std_err.
withVsWithoutPreprocessing <- function(dataset, classifier, with, without, model,
                                       hp = 3, preprocessing = "", default = "with") {
  if (!default %in% c("with", "without")) {
    stop("default should be 'with' or 'without'")
  }
  
  hyperparameters <- colnames(model)[seq_len(hp)]
  
  if (default == "without") {
    single_res   <- with
    single_label <- paste("With", preprocessing)
    grid_res     <- without
    grid_label   <- paste("Without", preprocessing)
  } else {
    single_res   <- without
    single_label <- paste("Without", preprocessing)
    grid_res     <- with
    grid_label   <- paste("With", preprocessing)
  }
  
  aux <- single_res |>
    collect_metrics() |>
    mutate(configuration = single_label) |>
    select(configuration, .metric, .estimator, mean, std_err)
  
  aux2 <- grid_res |>
    collect_metrics() |>
    semi_join(model[1, hyperparameters, drop = FALSE], by = hyperparameters) |>
    mutate(configuration = grid_label) |>
    select(configuration, .metric, .estimator, mean, std_err)
  
  bind_rows(aux2, aux) |>
    mutate(dataset = dataset, classifier = classifier, .before = 1)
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
# the scaling experiment below shows it helps kNN

rec_knn <- recipe(target ~ ., data = train) |>
  update_role(subject, new_role = "ID") |> 
  step_zv(all_numeric_predictors()) |>
  step_normalize(all_numeric_predictors())

mod_knn <- nearest_neighbor(
  mode = "classification",
  neighbors = tune(), weight_func = tune(), dist_power = tune()
) |> set_engine("kknn")

wf_knn <- workflow() |> add_recipe(rec_knn) |> add_model(mod_knn)

# reduced grid: the full 96-setting grid of models.R would take hours on 561
# dims, so weight_func/dist_power are fixed to the most common choice and only
# k is searched (same searched k values as all other datasets)
grid_knn <- tidyr::crossing(
  neighbors = c(1, 3, 5, 7, 9, 11, 15, 21),
  weight_func = "triangular",
  dist_power = 1
)

plan(multisession, workers = parallel::detectCores() - 1)
t <- system.time({
  res_knn <- tune_grid(wf_knn, resamples = folds, grid = grid_knn,
                     metrics = metrics_bin, control = ctrl)
})
parallel::detectCores() # 16 in my PC
plan(sequential)
runtimes <- add_time(runtimes, "kNN", "CV tuning (8 settings x 5 folds) + pallelel", t)

# save the CV tuning results and parameter plot
knn_grid <- collect_metrics(res_knn)
write.csv2(knn_grid, file.path(results_dir, "knn_grid.csv"))

p_knn <- autoplot(res_knn, metric = select_metric) +
  labs(title = "HAR kNN - tuning results")
ggsave(file.path(results_dir, "har_knn_params.png"), plot = p_knn, width = 7, height = 4)
print(p_knn)

print(show_best(res_knn, metric = select_metric, n = 20))

selected_knn <- one_se_select(res_knn, "neighbors")
selected_knn # k=5

wf_final <- finalize_workflow(wf_knn, selected_knn)

# with vs without scaling
# had to define neighbors=1, because the target has some very tiny levels
rec_knn_raw <- recipe(target ~ ., data = train) |>
  update_role(subject, new_role = "ID") |> 
  step_zv(all_numeric_predictors())

plain_knn_cv <- function(rec, k) {
  per_fold <- lapply(seq_len(nrow(folds)), function(j) {
    p   <- prep(rec, training = analysis(folds$splits[[j]]))
    xtr <- bake(p, analysis(folds$splits[[j]]))
    xva <- bake(p, assessment(folds$splits[[j]]))
    pred <- class::knn(as.matrix(select(xtr, -target)),
                       as.matrix(select(xva, -target)), cl = xtr$target, k = k)
    class_metrics(tibble(truth = xva$target, estimate = pred), truth = truth, estimate = estimate)
  })
  bind_rows(per_fold) %>% group_by(.metric, .estimator) %>%
    summarise(mean = mean(.estimate), std_err = sd(.estimate) / sqrt(n()),
              .groups = "drop")
}

set.seed(42)
plan(multisession, workers = parallel::detectCores() - 1)
t <- system.time(preprocess_compared <- bind_rows(
  plain_knn_cv(rec_knn,     selected_knn$neighbors) %>% mutate(configuration = "With scaling"),
  plain_knn_cv(rec_knn_raw, selected_knn$neighbors) %>% mutate(configuration = "Without scaling")
) %>%
  select(configuration, .metric, .estimator, mean, std_err) %>%
  mutate(dataset = "har", classifier = "kNN", .before = 1))
runtimes <- add_time(runtimes, "kNN", "scaling comparison (class::knn) + parallel", t)
print(preprocess_compared)


# CV vs holdout
t_cv <- system.time({
  res_cv <- fit_resamples(wf_final, resamples = folds, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "kNN", "CV (one model) + parallel", t_cv)

set.seed(123)
val_split <- group_mc_cv(train, subject, prop = 0.80, times=1)
t_holdout <- system.time({
  res_ho <- fit_resamples(wf_final, resamples = val_split, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "kNN", "Holdout (one model)", t_holdout)
hoVsCV <- holdoutVsCV("har", "kNN", res_ho, res_cv)
plan(sequential)

# final model + test prediction (timed)
lf <- last_fit(wf_final, split, metrics = metrics_bin)

#confusion matrix
knn_cm <- table(True= test$target, Predicted= collect_predictions(lf)$.pred_class)
knn_cm

knn_metrics <- collect_metrics(lf)
print(knn_metrics)

knn_cm <- as.data.frame.matrix(knn_cm)
write.csv2(knn_cm, "results/har/knn_cm.csv", row.names = T)
write.csv2(knn_metrics, file.path(results_dir, "har_knn_test_metrics.csv"))

####Decision Tree####
# trees need no scaling -> raw features keep interpretability

rec_tree <- recipe(target ~ ., data = train) |>
  update_role(subject, new_role = "ID") |>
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

plan(multisession, workers=parallel::detectCores() - 1)
t <- system.time({
  res_tree <- tune_grid(wf_tree, resamples = folds, grid = grid_tree,
                        metrics = metrics_bin, 
                        control = control_grid(parallel_over = "everything"))
})
runtimes <- add_time(runtimes, "Decision Tree", "CV tuning (96 settings x 5 folds) + parallel", t)
plan(sequential)

# save the CV tuning results and parameter plot
tree_cv <- collect_metrics(res_tree)
write.csv2(tree_cv, file.path(results_dir, "tree_grid.csv"))

p_tree <- autoplot(res_tree, metric = select_metric) +
  labs(title = "HAR decision tree - tuning results")
ggsave(file.path(results_dir, "har_tree_params.png"), plot = p_tree, width = 8, height = 5)
print(p_tree)

print(show_best(res_tree, metric = select_metric, n = 20))

selected_tree <- one_se_select(res_tree, "tree_depth")
selected_tree # 0.01, 5, 5

wf_final <- finalize_workflow(wf_tree, selected_tree)

# CV vs holdout
plan(multisession, workers=parallel::detectCores() - 1)
t_cv <- system.time({
  res_cv <- fit_resamples(wf_final, resamples = folds, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "Decision Tree", "CV (one model) + parallel", t_cv)
plan(sequential)

set.seed(123)
t_holdout <- system.time({
  res_ho <- fit_resamples(wf_final, resamples = val_split, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "Decision Tree", "Holdout (one model)", t_holdout)
hoVsCV2 <- holdoutVsCV("har", "Decision Tree", res_ho, res_cv)
hoVsCV %<>% bind_rows(hoVsCV2)

# final model + test prediction (timed)
t <- system.time(last_tree <- last_fit(wf_final, split, metrics = metrics_bin))
runtimes <- add_time(runtimes, "Decision Tree", "final fit + test prediction", t)
tree_metrics <- collect_metrics(last_tree)
print(tree_metrics)
write_csv2(tree_metrics, file.path(results_dir, "tree_test_metrics.csv"))

#confusion matrix
tree_cm <- table(True= test$target, Predicted= collect_predictions(last_tree)$.pred_class)
tree_cm 

tree_cm <- as.data.frame.matrix(tree_cm)
write.csv2(tree_cm, "results/har/tree_cm.csv", row.names = T)

final_workflow_fit <- extract_workflow(last_tree)
final_tree_fit <- extract_fit_engine(final_workflow_fit)

pdf("results/har/my_tree.pdf", width = 11, height = 5)
rpart.plot(final_tree_fit, type=0, cex=.7, extra=0, roundint=FALSE, box.palette = 0)
dev.off()

####Naive Bayes####
# HAR predictors are numeric with no NAs -> no imputation/novel/dummy steps needed.
# parsnip naive_Bayes with the Kernel Smoothness tuned (same 8 values as the
# primary-tumor NB code)

rec_nb <- recipe(target ~ ., data = train) |>
  step_zv(all_predictors()) |>
  step_upsample(target, over_ratio = 1)

mod_nb <- naive_Bayes(smoothness = tune()) |>
  set_engine("naivebayes") |>
  set_mode("classification")

wf_nb <- workflow() |> add_recipe(rec_nb) |> add_model(mod_nb)

grid_nb <- tidyr::crossing(smoothness = c(0.5, 1, 1.5, 2, 3, 5))

plan(multisession, workers=parallel::detectCores() - 1)
t <- system.time(
  res_nb <- tune_grid(wf_nb, resamples = folds, grid = grid_nb,
                      metrics = metrics_bin, control = ctrl)
)
runtimes <- add_time(runtimes, "Naive Bayes", "CV tuning (8 settings x 5 folds) + parallel", t)
plan(sequential)

# save immediately: CV results + parameter plot
nb_cv <- collect_metrics(res_nb)
write_csv(nb_cv, file.path(results_dir, "nb_grid.csv"))

p_nb <- autoplot(res_nb, metric = select_metric) +
  labs(title = "HAR Naive Bayes - smoothness tuning")
ggsave(file.path(results_dir, "har_nb_params.png"), plot = p_nb, width = 7, height = 4)
print(p_nb)

print(show_best(res_nb, metric = select_metric, n = 5))

# 1-SE rule (manual, like the primary-tumor code): among settings within 1 SE
# of the best mean take the largest Laplace (smoother = simpler), ties -> higher mean
best_tbl <- nb_cv |> filter(.metric == select_metric)
top_row <- best_tbl |> slice_max(mean, n = 1)
cutoff <- top_row$mean - top_row$std_err

selected_nb <- best_tbl |>
  filter(mean >= cutoff) |>
  arrange(desc(smoothness), desc(mean)) |>
  slice(1)
selected_nb # 2

wf_nb_final <- finalize_workflow(wf_nb, selected_nb)

# CV vs holdout
plan(multisession, workers=parallel::detectCores() - 1)
t_cv <- system.time({
  res_cv <- fit_resamples(wf_nb_final, resamples = folds, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "Naive Bayes", "CV (one model) + parallel", t_cv)
plan(sequential)

set.seed(123)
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
write_csv(nb_metrics, file.path(results_dir, "nb_test_metrics.csv"))

#confusion matrix
nb_cm <- table(True= test$target, Predicted= collect_predictions(last_nb)$.pred_class)
nb_cm
nb_cm <- as.data.frame.matrix(nb_cm)
write.csv2(nb_cm, "results/har/nb_cm.csv", row.names = T)
saveRDS(selected_nb, "results/har/selected_nb.rds")

# summary tables
hoVsCV_all <- hoVsCV
write_csv2(hoVsCV_all, file.path(results_dir, "har_cv_vs_holdout.csv"))
write_csv2(preprocess_compared, file.path(results_dir, "har_with_vs_without_oversampling.csv"))
write_csv2(runtimes, file.path(results_dir, "har_runtimes.csv"))

saveRDS(preprocess_compared, file.path(results_dir, "har_scaling.rds"))
saveRDS(list(knn = selected_knn, tree = selected_tree, nb = selected_nb),
        file.path(results_dir, "har_best_settings.rds"))
