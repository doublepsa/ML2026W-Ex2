#IMPORTANT: Open inside the project, otherwise, the paths may not work properly

#libraries
library(tidymodels)
library(tune)
library(readr)
library(magrittr)
library(scales)
library(forcats)
library(rpart.plot)
library(tictoc)
library(themis)
library(discrim)

#loading
tumorData <- read_csv("data/primary_tumor/primary-tumor.data", col_names = FALSE)
tumor_names <- c("target", "age",  "sex", "histologic-type", "degree-of-diffe", 
                 "bone", "bone-marrow", "lung", "pleura", "peritoneum", "liver", 
                 "brain", "skin", "neck", "supraclavicular", "axillar", 
                 "mediastinum", "abdominal")
colnames(tumorData) <- tumor_names #covariates' names

#NAs handling
tumorData %<>% mutate(across(where(is.character), ~na_if(.x, "?")))

#treat covariates as factors (they are all categorical)
tumorData %<>% mutate(across(all_of(tumor_names), as.factor))

target_names <- c("lung", "head & neck", "esophasus", "thyroid", "stomach", "duoden & sm.int",
                 "colon", "rectum", "anus", "salivary glands", "pancreas", "gallblader",
                 "liver", "kidney", "bladder", "testis", "prostate", "ovary", "corpus uteri", 
                 "cervix uteri", "vagina", "breast") # 22, but there are 21 levels on target

#check
table(tumorData$target)

target_names <- target_names[-9] #remove anus, not appears on data

tumorData %<>% mutate(target = factor(target, labels = target_names))

#that gives us a feeling of how the data is structured
summary(tumorData)

#only degree of diffe and histologic type have a relevant number of NAs (> 1)

#I will gather all the classes with low frequency together
tumorData %<>% mutate(target = fct_lump_min(target, min = 4, other_level = "other"))

#check again
table(tumorData$target)

# 5-fold CV and metrics
set.seed(42)
split <- initial_split(tumorData, strata = target, prop = 0.8)
train <- training(split); test <- testing(split)
folds <- vfold_cv(train, v = 5, strata = target)

bal_accuracy2 = metric_tweak("bal_accuracy2", bal_accuracy, 
                             estimator="macro_weighted")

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

metrics_bin <- metric_set(
  roc_auc,
  accuracy,
  f1_macro,
  bal_accuracy2
)

runtimes <- tibble(classifier = character(), step = character(), seconds = numeric())
add_time <- function(rt, classifier, step, t) {
  bind_rows(rt, tibble(classifier = classifier, step = step, seconds = t[["elapsed"]]))
}

# Combines and compares evaluation metrics from Holdout and Cross-Validation runs.
#
# Parameters:
#   dataset    - Character. Name of the dataset (e.g., "primary_tumor").
#   classifier - Character. Name of the model/algorithm (e.g., "kNN").
#   holdout    - tune_results / resample_results. Single-split Holdout evaluation results.
#   cv         - tune_results / resample_results. Cross-Validation evaluation results.
#
# Returns:
#   A data frame with columns: dataset, classifier, configuration, .metric,
#   .estimator, mean, and std_err.
holdoutVsCV <- function(dataset, classifier, holdout, cv){
  aux <- holdout |> collect_metrics() |> mutate(configuration = "Holdout", .before=1)
  aux2 <- cv |> collect_metrics() |> mutate(configuration = "CV", .before=1)
  aux %<>% rbind(aux2) |> 
  select(configuration, .metric, .estimator, mean, std_err) |> 
    mutate(dataset = dataset, classifier = classifier, .before = 1)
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

####kNN####

rec_knn <- recipe(target ~ ., data = train) |>
  step_novel(all_nominal_predictors()) |>
  step_unknown(all_nominal_predictors()) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |> 
  step_zv(all_predictors())

mod_knn <- nearest_neighbor(
  mode = "classification",
  neighbors = tune(), weight_func = tune(), dist_power = tune()
) |> set_engine("kknn")

wf_knn <- workflow() |> add_recipe(rec_knn) |> add_model(mod_knn)

tiny_grid <- tidyr::crossing(
  neighbors   = c(1, 3, 5, 7, 9, 11, 15, 21),
  weight_func = c("rectangular","triangular", "gaussian"),
  dist_power  = c(0.1, 0.5, 1, 2)
)

options(tidymodels.dark = TRUE)
ctrl <- control_grid(save_pred = F, save_workflow = F, verbose = TRUE)

t <- system.time(
  res_knn <- tune_grid(
    wf_knn, resamples = folds, grid = tiny_grid,
    metrics = metrics_bin, control = ctrl
  )
)
runtimes <- add_time(runtimes, "kNN", "CV tuning (96 settings x 5 folds)", t)
autoplot(res_knn)

metrics_knn <- collect_metrics(res_knn)
show_best(res_knn, metric = "bal_accuracy2", n = 20) |> View()

#this does not work, so I changed for the code below, after investigation above
#select_by_one_std_err(res_knn, metric = "bal_accuracy2", desc(neighbors))

best_tbl <- collect_metrics(res_knn) |> filter(.metric == "bal_accuracy2")
top_row  <- best_tbl |> slice_max(mean, n = 1)
cutoff   <- top_row$mean - top_row$std_err

selected_knn <- best_tbl |>
  filter(mean >= cutoff) |>
  arrange(desc(neighbors), desc(mean)) |>
  slice(1)
selected_knn # 21, gaussian, 1

wf_final <- finalize_workflow(wf_knn, selected_knn)

# with vs without oversampling
# had to define neighbors=1, because the target has some very tiny levels
rec_knn_with_smote <- recipe(target ~ ., data = train) |>
  step_novel(all_nominal_predictors()) |>
  step_impute_mode(all_nominal_predictors()) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |> 
  step_zv(all_predictors()) |> 
  step_smote(target, over_ratio = 1, neighbors = 1)
  
wf_knn %<>% update_recipe(rec_knn_with_smote) %>% finalize_workflow(selected_knn)

res_knn_with_smote <- fit_resamples(wf_knn, resamples = folds, metrics = metrics_bin)

preprocess_compared <- withVsWithoutPreprocessing("primary_tumor", "kNN", res_knn_with_smote, 
                                                  res_knn, selected_knn, 3, "oversampling", "without")

# with mode vs with unknown category
rec_knn_with_mode <- recipe(target ~ ., data = train) |>
  step_novel(all_nominal_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors())

wf_knn %<>% update_recipe(rec_knn_with_mode) %>% finalize_workflow(selected_knn)

res_knn_with_mode <- fit_resamples(wf_knn, resamples = folds, metrics = metrics_bin)

#here I make an adaptation, as with is with imputation, without is without it, 
#but with a new level, rather than don't having nothing
preprocess_compared2 <- withVsWithoutPreprocessing("primary_tumor", "kNN", 
                                                   res_knn_with_mode, res_knn, 
                                                   selected_knn, 3, "imputation", "without")
preprocess_compared %<>% bind_rows(preprocess_compared2)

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
hoVsCV <- holdoutVsCV("primary_tumor", "kNN", res_ho, res_cv)

# final model
lf <- last_fit(wf_final, split, metrics = metrics_bin)

#confusion matrix
knn_cm <- table(True= test$target, Predicted= lf[[5]][[1]]$`.pred_class`)
knn_cm

knn_metrics <- collect_metrics(lf)
print(knn_metrics)

# I'm saving as RDS, because it is cleaner for R and in this phase I'm still neither
# using this to plot nor for a table, we'll do that once we gather all the results from
# every 12 final models
saveRDS(knn_metrics, "results/primary_tumor/knn_test_metrics.rds")
knn_cm <- as.data.frame.matrix(knn_cm)
write.csv2(knn_cm, "results/primary_tumor/knn_cm.csv", row.names = T)
saveRDS(selected_knn, "results/primary_tumor/selected_knn.rds")
saveRDS(metrics_knn, "results/primary_tumor/knn_grid.rds")

####Decision Tree####
rec_tree <- recipe(target ~ ., data = train) |>
  step_novel(all_nominal_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |>
  step_zv(all_predictors())

mod_tree <- decision_tree(
  cost_complexity = tune(),
  tree_depth     = tune(),
  min_n          = tune()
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

options(tidymodels.dark = TRUE)
ctrl <- control_grid(save_pred = F, save_workflow = F, verbose = TRUE)

t <- system.time({
res_tree <- tune_grid(wf_tree, resamples = folds, grid = grid_tree, 
                            metrics = metrics_bin, control = ctrl)
})
runtimes <- add_time(runtimes, "Decision Tree", "CV tuning (96 settings x 5 folds)", t)
autoplot(res_tree)

metrics_tree <- collect_metrics(res_tree)
show_best(res_tree, metric = "bal_accuracy2", n = 20) |> View()

#select_by_one_std_err does not work properly, so I changed for the code below
best_tbl <- collect_metrics(res_tree) |> filter(.metric == "bal_accuracy2")
top_row  <- best_tbl |> slice_max(mean, n = 1, with_ties = F)
cutoff   <- top_row$mean - top_row$std_err

selected_tree <- best_tbl |>
  filter(mean >= cutoff) |>
  arrange(tree_depth, desc(mean)) |>
  slice(1)
selected_tree # 0.0001, 5, 5

wf_final <- finalize_workflow(wf_tree, selected_tree)

# with vs without oversampling
rec_tree_with_upsample <- recipe(target ~ ., data = train) |>
  step_novel(all_nominal_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |>
  step_zv(all_predictors()) |> 
  step_upsample(target, over_ratio = 1)

wf_tree %<>% update_recipe(rec_tree_with_upsample) %>% finalize_workflow(selected_tree)

res_tree_with_upsample <- fit_resamples(wf_tree, resamples = folds, metrics = metrics_bin)

preprocess_compared2 <- withVsWithoutPreprocessing("primary_tumor", "Decision Tree", 
                                                  res_tree_with_upsample, res_tree, 
                                                  selected_tree, 3, "oversampling", "without")
preprocess_compared %<>% bind_rows(preprocess_compared2)

# with mode vs with unknown category
rec_tree_with_unknown <- recipe(target ~ ., data = train) |>
  step_novel(all_nominal_predictors()) |> 
  step_unknown(all_nominal_predictors()) |>
  step_zv(all_predictors())

wf_tree %<>% update_recipe(rec_tree_with_unknown) %>% finalize_workflow(selected_tree)

res_tree_with_unknown <- fit_resamples(wf_tree, resamples = folds, metrics = metrics_bin)

#here I make an adaptation, as with is with imputation, without is without it, 
#but with a new level, rather than don't having nothing
preprocess_compared2 <- withVsWithoutPreprocessing("primary_tumor", "Decision Tree", 
                                                   res_tree, res_tree_with_unknown, 
                                                   selected_tree, 3, "imputation")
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
hoVsCV2 <- holdoutVsCV("primary_tumor", "Decision Tree", res_ho, res_cv)
hoVsCV %<>% bind_rows(hoVsCV2)

# final model
last_tree    <- last_fit(wf_final, split, metrics = metrics_bin)
tree_metrics <- collect_metrics(last_tree)
print(tree_metrics)
saveRDS(tree_metrics, "results/primary_tumor/tree_test_metrics.rds")

#confusion matrix
tree_cm <- table(True= test$target, Predicted= last_tree[[5]][[1]]$`.pred_class`)
tree_cm

tree_cm <- as.data.frame.matrix(tree_cm)
write.csv2(tree_cm, "results/primary_tumor/tree_cm.csv", row.names = T)
saveRDS(selected_tree, "results/primary_tumor/selected_tree.rds")
saveRDS(metrics_tree, "results/primary_tumor/tree_grid.rds")

final_workflow_fit <- extract_workflow(last_tree)
final_tree_fit <- extract_fit_engine(final_workflow_fit)

pdf("results/primary_tumor/minha_arvore_alta_res.pdf", width = 11, height = 5)
rpart.plot(final_tree_fit, type=0, cex=.7, extra=0, roundint=FALSE, box.palette = 0)
dev.off()

####Naive Bayes####

rec_nb <- recipe(target ~ ., data = train) |>
  step_novel(all_nominal_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |>
  step_zv(all_predictors()) |> 
  step_upsample(target, over_ratio = 1)

mod_nb <- naive_Bayes(Laplace = tune()) |>
  set_engine("naivebayes") |>
  set_mode("classification")

wf_nb <- workflow() |> add_recipe(rec_nb) |> add_model(mod_nb)

tiny_grid <- tidyr::crossing(
  Laplace = c(0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5, 10)
)

ctrl <- control_grid(save_pred = F, save_workflow = F, verbose = TRUE)

t <- system.time(
  res_nb <- tune_grid(
    wf_nb, resamples = folds, grid = tiny_grid,
    metrics = metrics_bin, control = ctrl
  )
)
runtimes <- add_time(runtimes, "Naive Bayes", "CV tuning (8 settings x 5 folds)", t)
autoplot(res_nb)

metrics_nb <- collect_metrics(res_nb)
show_best(res_nb, metric = "bal_accuracy2")

#select_by_one_std_err did not work properly, so I changed for the manual code below

best_tbl <- collect_metrics(res_nb) |> filter(.metric == "bal_accuracy2")
top_row  <- best_tbl |> slice_max(mean, n = 1)
cutoff   <- top_row$mean - top_row$std_err

selected_nb <- best_tbl |>
  filter(mean >= cutoff) |>
  arrange(desc(Laplace), desc(mean)) |>
  slice(1)
selected_nb # 10

wf_final <- finalize_workflow(wf_nb, selected_nb)

# with vs without oversampling
rec_nb_without_upsample <- recipe(target ~ ., data = train) |>
  step_novel(all_nominal_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |>
  step_zv(all_predictors())

wf_nb %<>% update_recipe(rec_nb_without_upsample) %>% finalize_workflow(selected_nb)

res_nb_without_upsample <- fit_resamples(wf_nb, resamples = folds, metrics = metrics_bin)

preprocess_compared2 <- withVsWithoutPreprocessing("primary_tumor", "Naive Bayes", 
                                                   res_nb, res_nb_without_upsample, 
                                                   selected_nb, 1, "oversampling", "with")
preprocess_compared %<>% bind_rows(preprocess_compared2)

# with mode vs with unknown category
rec_nb_with_unknown <- recipe(target ~ ., data = train) |>
  step_novel(all_nominal_predictors()) |> 
  step_unknown(all_nominal_predictors()) |>
  step_zv(all_predictors())

wf_nb %<>% update_recipe(rec_nb_with_unknown) %>% finalize_workflow(selected_nb)

res_nb_with_unknown <- fit_resamples(wf_nb, resamples = folds, metrics = metrics_bin)

#here I make an adaptation, as with is with imputation, without is without it, 
#but with a new level, rather than don't having nothing
preprocess_compared2 <- withVsWithoutPreprocessing("primary_tumor", "Naive Bayes", 
                                                   res_nb, res_nb_with_unknown, 
                                                   selected_nb, 1, "imputation")
preprocess_compared %<>% bind_rows(preprocess_compared2)

# CV vs holdout
t_cv <- system.time({
  res_cv <- fit_resamples(wf_final, resamples = folds, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "Naive Bayes", "CV (one model)", t_cv)

set.seed(123)
val_split <- mc_cv(train, prop = 0.80, strata = target, times=1)
t_holdout <- system.time({
  res_ho <- fit_resamples(wf_final, resamples = val_split, metrics = metrics_bin)
})
runtimes <- add_time(runtimes, "Naive Bayes", "Holdout (one model)", t_holdout)
hoVsCV2 <- holdoutVsCV("primary_tumor", "Naive Bayes", res_ho, res_cv)
hoVsCV %<>% bind_rows(hoVsCV2)

# final model
last_nb    <- last_fit(wf_final, split, metrics = metrics_bin)
nb_metrics <- collect_metrics(last_nb)
print(nb_metrics)

saveRDS(nb_metrics, "results/primary_tumor/nb_test_metrics.rds")
saveRDS(hoVsCV, "results/primary_tumor/hoVsCV.rds")
saveRDS(preprocess_compared, "results/primary_tumor/preprocessing.rds")
saveRDS(runtimes, "results/primary_tumor/runtimes.rds")
saveRDS(metrics_nb, "results/primary_tumor/nb_grid.rds")

#confusion matrix
nb_cm <- table(True= test$target, Predicted= last_nb[[5]][[1]]$`.pred_class`)
nb_cm

nb_cm <- as.data.frame.matrix(nb_cm)
write.csv2(nb_cm, "results/primary_tumor/nb_cm.csv", row.names = T)
saveRDS(selected_nb, "results/primary_tumor/selected_nb.rds")
