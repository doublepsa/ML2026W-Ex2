# =================================================================
# Venue Types (Kaggle, large dataset) - Exercise 2, Group 55
# Same framework and output format as code/primary_tumor.R:
#   seed 42, stratified 80/20 split, 5-fold CV on the 80 %,
#   kNN + decision tree + Naive Bayes, 1-SE selection,
#   holdout vs CV, with vs without preprocessing, results as .rds
# Run from the repository root (working directory = ML2026W-Ex2).
# Packages: tidymodels, kknn, rpart, discrim, naivebayes, themis
# =================================================================

library(tidymodels)
library(readr)
library(magrittr)
library(discrim)    # naive_Bayes()
library(themis)     # step_upsample()

dataset     <- "venue_types"
data_dir    <- "data/venue_types"
results_dir <- "results/venue_types"
dir.create(results_dir, showWarnings = FALSE, recursive = TRUE)

# macro-F1 = Kaggle metric -> used to select the best setting
select_metric <- "f1_macro"


# ---------------------------------------------------------------
# 1. Load data + preprocessing shared by all classifiers
# ---------------------------------------------------------------
venue  <- read_csv(file.path(data_dir, "VenueTypesID.shuf.lrn.csv"))
kaggle <- read_csv(file.path(data_dir, "VenueTypesID.shuf.tes.csv"))  # no class

# "-" in column names causes trouble in formulas: n-bank-100m -> n.bank.100m
names(venue)  <- make.names(names(venue))
names(kaggle) <- make.names(names(kaggle))

# class: 1 = restaurant, 2 = cafe, 3 = fast food, 4 = bar or pub
venue %<>% rename(target = class) %>% mutate(target = factor(target))
table(venue$target)

# opening/closing hour are missing mostly because has.opening.hours = "no"
# (structurally missing, not random) -> code as -1 instead of imputing a mean
table(venue$has.opening.hours, is.na(venue$opens.at.h))
fill_hours <- function(df) {
  df %>% mutate(across(c(opens.at.h, closes.at.h), ~ replace_na(.x, -1)))
}
venue  <- fill_hours(venue)
kaggle <- fill_hours(kaggle)

# text columns -> factors with the same levels in both files
# (the Kaggle test file has levels never seen in training, e.g. smoking = "other")
cat_cols <- names(kaggle)[sapply(kaggle, is.character)]
for (col in cat_cols) {
  lv <- union(unique(venue[[col]]), unique(kaggle[[col]]))
  venue[[col]]  <- factor(venue[[col]],  levels = lv)
  kaggle[[col]] <- factor(kaggle[[col]], levels = lv)
}

kaggle_ids <- kaggle$ID; kaggle %<>% select(-ID)
venue %<>% select(-ID)


# ---------------------------------------------------------------
# 2. Split, folds, metrics, helper functions
# ---------------------------------------------------------------
set.seed(42)
split <- initial_split(venue, strata = target, prop = 0.8)
train <- training(split); test <- testing(split)
folds <- vfold_cv(train, v = 5, strata = target)

bal_accuracy2 <- metric_tweak("bal_accuracy2", bal_accuracy,
                              estimator = "macro_weighted")

# macro-F1 exactly as Kaggle computes it (a class that is never predicted
# counts as F1 = 0; yardstick's f_meas would drop it from the average)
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

metrics_bin   <- metric_set(yardstick::roc_auc, yardstick::accuracy, f1_macro, bal_accuracy2)
class_metrics <- metric_set(yardstick::accuracy, f1_macro, bal_accuracy2)  # no probabilities

runtimes <- tibble(classifier = character(), step = character(), seconds = numeric())
add_time <- function(rt, classifier, step, t) {
  bind_rows(rt, tibble(classifier = classifier, step = step, seconds = t[["elapsed"]]))
}

# 1-SE rule (same logic as code/primary_tumor.R): best mean minus its std. error
# = cut-off; among the settings above it take the simplest (order in ...)
select_1se <- function(res, metric, ...) {
  tbl <- collect_metrics(res) %>% filter(.metric == metric)
  top <- tbl %>% slice_max(mean, n = 1, with_ties = FALSE)
  tbl %>% filter(mean >= top$mean - top$std_err) %>%
    arrange(..., desc(mean)) %>% slice(1)
}

# --- copied from code/primary_tumor.R (same output format) ---
holdoutVsCV <- function(dataset, classifier, holdout, cv){
  aux <- holdout |> collect_metrics() |> mutate(configuration = "Holdout", .before=1)
  aux2 <- cv |> collect_metrics() |> mutate(configuration = "CV", .before=1)
  aux %<>% rbind(aux2) |>
    select(configuration, .metric, .estimator, mean, std_err) |>
    mutate(dataset = dataset, classifier = classifier, .before = 1)
}

withVsWithoutPreprocessing <- function(dataset, classifier, with, without, model,
                                       hp = 3, preprocessing = "", default = "with") {
  if (!default %in% c("with", "without")) {
    stop("default should be 'with' or 'without'")
  }
  hyperparameters <- colnames(model)[seq_len(hp)]
  if (default == "without") {
    single_res <- with;    single_label <- paste("With", preprocessing)
    grid_res   <- without; grid_label   <- paste("Without", preprocessing)
  } else {
    single_res <- without; single_label <- paste("Without", preprocessing)
    grid_res   <- with;    grid_label   <- paste("With", preprocessing)
  }
  aux <- single_res |> collect_metrics() |>
    mutate(configuration = single_label) |>
    select(configuration, .metric, .estimator, mean, std_err)
  aux2 <- grid_res |> collect_metrics() |>
    semi_join(model[1, hyperparameters, drop = FALSE], by = hyperparameters) |>
    mutate(configuration = grid_label) |>
    select(configuration, .metric, .estimator, mean, std_err)
  bind_rows(aux2, aux) |>
    mutate(dataset = dataset, classifier = classifier, .before = 1)
}
# -------------------------------------------------------------

# holdout vs CV for one finalised workflow (as in code/primary_tumor.R)
run_holdout_vs_cv <- function(wf_final, classifier) {
  t_cv <- system.time(res_cv <- fit_resamples(wf_final, resamples = folds,
                                              metrics = metrics_bin))
  runtimes <<- add_time(runtimes, classifier, "CV (one model)", t_cv)
  set.seed(123)
  val_split <- mc_cv(train, prop = 0.80, strata = target, times = 1)
  t_ho <- system.time(res_ho <- fit_resamples(wf_final, resamples = val_split,
                                              metrics = metrics_bin))
  runtimes <<- add_time(runtimes, classifier, "Holdout (one model)", t_ho)
  holdoutVsCV(dataset, classifier, res_ho, res_cv)
}

# final model on the 80 %, evaluated once on the 20 % test set; saves results
run_final <- function(wf_final, selected, res_grid, prefix) {
  lf <- last_fit(wf_final, split, metrics = metrics_bin)
  cm <- table(True = test$target, Predicted = collect_predictions(lf)$.pred_class)
  print(cm)
  saveRDS(collect_metrics(lf), file.path(results_dir, paste0(prefix, "_test_metrics.rds")))
  saveRDS(selected,            file.path(results_dir, paste0("selected_", prefix, ".rds")))
  saveRDS(collect_metrics(res_grid), file.path(results_dir, paste0(prefix, "_grid.rds")))
  write.csv2(as.data.frame.matrix(cm), file.path(results_dir, paste0(prefix, "_cm.csv")),
             row.names = TRUE)
  print(collect_metrics(lf))
  lf
}

ctrl <- control_grid(save_pred = FALSE, save_workflow = FALSE, verbose = TRUE)


# ---------------------------------------------------------------
# 3. kNN
# ---------------------------------------------------------------
rec_knn <- recipe(target ~ ., data = train) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors()) |>
  step_normalize(all_numeric_predictors())

mod_knn <- nearest_neighbor(mode = "classification", neighbors = tune(),
                            weight_func = tune(), dist_power = tune()) |>
  set_engine("kknn")
wf_knn <- workflow() |> add_recipe(rec_knn) |> add_model(mod_knn)

# large data set -> only k is tuned (as for HAR); weight_func and dist_power
# fixed as in the HAR script. k = common grid (1-21) + larger values,
# because the optimum for Venue lies above 21.
grid_knn <- tidyr::crossing(neighbors   = c(1, 3, 5, 7, 9, 11, 15, 21, 41, 61, 81),
                            weight_func = "triangular",
                            dist_power  = 1)

t <- system.time(
  res_knn <- tune_grid(wf_knn, resamples = folds, grid = grid_knn,
                       metrics = metrics_bin, control = ctrl))
runtimes <- add_time(runtimes, "kNN", "CV tuning (11 settings x 5 folds)", t)

selected_knn <- select_1se(res_knn, select_metric, desc(neighbors))  # larger k = simpler
selected_knn
wf_final_knn <- finalize_workflow(wf_knn, selected_knn)

# --- with vs without scaling -----------------------------------
# kknn ALWAYS standardises internally (also when predicting), so with kknn
# both variants are identical (we checked). For a real comparison we use
# class::knn (plain kNN, no internal scaling) with the selected k on the
# same folds; rows have the same format as withVsWithoutPreprocessing().
rec_knn_raw <- recipe(target ~ ., data = train) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors())                        # same, but NO normalisation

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
t <- system.time(preprocess_compared <- bind_rows(
  plain_knn_cv(rec_knn,     selected_knn$neighbors) %>% mutate(configuration = "With scaling"),
  plain_knn_cv(rec_knn_raw, selected_knn$neighbors) %>% mutate(configuration = "Without scaling")
) %>%
  select(configuration, .metric, .estimator, mean, std_err) %>%
  mutate(dataset = dataset, classifier = "kNN", .before = 1))
runtimes <- add_time(runtimes, "kNN", "scaling comparison (class::knn)", t)
print(preprocess_compared)

hoVsCV   <- run_holdout_vs_cv(wf_final_knn, "kNN")
last_knn <- run_final(wf_final_knn, selected_knn, res_knn, "knn")


# ---------------------------------------------------------------
# 4. Decision tree
# ---------------------------------------------------------------
rec_tree <- recipe(target ~ ., data = train)   # rpart handles factors, no scaling

mod_tree <- decision_tree(cost_complexity = tune(), tree_depth = tune(),
                          min_n = tune()) |>
  set_engine("rpart") |> set_mode("classification")
wf_tree <- workflow() |> add_recipe(rec_tree) |> add_model(mod_tree)

# same searched values as code/primary_tumor.R (96 settings)
grid_tree <- grid_regular(cost_complexity(range = c(-4, -1)),
                          tree_depth(range = c(3L, 17L)),
                          min_n(range = c(5L, 40L)),
                          levels = c(4, 8, 3))

t <- system.time(
  res_tree <- tune_grid(wf_tree, resamples = folds, grid = grid_tree,
                        metrics = metrics_bin, control = ctrl))
runtimes <- add_time(runtimes, "Decision Tree", "CV tuning (96 settings x 5 folds)", t)

selected_tree <- select_1se(res_tree, select_metric, tree_depth)  # shallower = simpler
selected_tree
wf_final_tree <- finalize_workflow(wf_tree, selected_tree)

# with vs without oversampling (smaller classes upsampled in the training folds)
rec_tree_up <- recipe(target ~ ., data = train) |> step_upsample(target, over_ratio = 1)
res_tree_up <- fit_resamples(wf_final_tree |> update_recipe(rec_tree_up),
                             resamples = folds, metrics = metrics_bin)
preprocess_compared %<>% bind_rows(
  withVsWithoutPreprocessing(dataset, "Decision Tree", res_tree_up, res_tree,
                             selected_tree, 3, "oversampling", "without"))

hoVsCV    <- bind_rows(hoVsCV, run_holdout_vs_cv(wf_final_tree, "Decision Tree"))
last_tree <- run_final(wf_final_tree, selected_tree, res_tree, "tree")


# ---------------------------------------------------------------
# 5. Naive Bayes (numeric features via kernel density estimates)
# ---------------------------------------------------------------
# smoothness = bandwidth adjustment of the kernel densities (numeric features)
# Laplace    = Laplace correction (categorical features)
rec_nb <- recipe(target ~ ., data = train) |> step_zv(all_predictors())

mod_nb <- naive_Bayes(smoothness = tune(), Laplace = tune()) |>
  set_engine("naivebayes") |> set_mode("classification")
wf_nb <- workflow() |> add_recipe(rec_nb) |> add_model(mod_nb)

# Laplace values as in code/primary_tumor.R
grid_nb <- tidyr::crossing(smoothness = c(0.5, 1, 1.5, 2, 3, 5),
                           Laplace    = c(0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5, 10))

t <- system.time(
  res_nb <- tune_grid(wf_nb, resamples = folds, grid = grid_nb,
                      metrics = metrics_bin, control = ctrl))
runtimes <- add_time(runtimes, "Naive Bayes", "CV tuning (48 settings x 5 folds)", t)

# smoother densities and more Laplace smoothing = simpler
selected_nb <- select_1se(res_nb, select_metric, desc(smoothness), desc(Laplace))
selected_nb
wf_final_nb <- finalize_workflow(wf_nb, selected_nb)

# with vs without oversampling
rec_nb_up <- rec_nb |> step_upsample(target, over_ratio = 1)
res_nb_up <- fit_resamples(wf_final_nb |> update_recipe(rec_nb_up),
                           resamples = folds, metrics = metrics_bin)
preprocess_compared %<>% bind_rows(
  withVsWithoutPreprocessing(dataset, "Naive Bayes", res_nb_up, res_nb,
                             selected_nb, 2, "oversampling", "without"))

hoVsCV  <- bind_rows(hoVsCV, run_holdout_vs_cv(wf_final_nb, "Naive Bayes"))
last_nb <- run_final(wf_final_nb, selected_nb, res_nb, "nb")


# ---------------------------------------------------------------
# 6. Save combined results (same file names as code/primary_tumor.R)
# ---------------------------------------------------------------
print(hoVsCV, n = Inf)
print(preprocess_compared, n = Inf)
print(runtimes, n = Inf)
saveRDS(hoVsCV,              file.path(results_dir, "hoVsCV.rds"))
saveRDS(preprocess_compared, file.path(results_dir, "preprocessing.rds"))
saveRDS(runtimes,            file.path(results_dir, "runtimes.rds"))


# ---------------------------------------------------------------
# 7. Kaggle submissions: refit on ALL labelled data, predict test file
# ---------------------------------------------------------------
write_submission <- function(wf_final, file) {
  pred <- predict(fit(wf_final, data = venue), kaggle)$.pred_class
  write_csv(tibble(ID = kaggle_ids, class = pred), file.path(results_dir, file))
  print(table(pred))   # sanity check: all 4 classes should appear
}
write_submission(wf_final_knn,  "submission_knn.csv")
write_submission(wf_final_tree, "submission_tree.csv")
write_submission(wf_final_nb,   "submission_nb.csv")

sessionInfo()
