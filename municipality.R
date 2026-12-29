# =================================================================
# Municipality Growth (Kaggle, small dataset) - Exercise 2, Group 55
# Same framework as the other datasets:
#   seed 42, stratified 80/20 holdout, 5-fold CV on the 80 %,
#   kNN + decision tree + Naive Bayes, same searched values as
#   primary_tumor/models.R, selection by the 1-SE rule.
# NOTE: drafted with Claude (genAI), based on venue_types.R
#       -> document in the report's genAI section.
# Packages: install.packages(c("tidymodels", "kknn", "rpart",
#                              "discrim", "naivebayes"))
# =================================================================

library(readr)
library(dplyr)
library(magrittr)
library(tidymodels)
library(discrim)      # naive_Bayes() model
library(ggplot2)

set.seed(42)
data_dir    <- "data"
results_dir <- "results"
dir.create(results_dir, showWarnings = FALSE)

# macro-F1 as on Kaggle (see section 3) - the competition metric
select_metric <- "f1_macro"


# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
muni   <- read_csv(file.path(data_dir, "MunicipalityGrowthID.shuf.lrn.csv"))
kaggle <- read_csv(file.path(data_dir, "MunicipalityGrowthID.shuf.tes.csv"))

names(muni)   <- make.names(names(muni))     # pop-log10 -> pop.log10
names(kaggle) <- make.names(names(kaggle))

# class: 1 = population shrank (> 2 %), 0 = grew (> 2 %)
muni %<>% rename(target = class) %>% mutate(target = factor(target, levels = c(0, 1)))
table(muni$target)                  # 0: 138, 1: 88

kaggle_ids <- kaggle$ID; kaggle %<>% select(-ID)
muni %<>% select(-ID)

# all 26 features are numeric; missing values are spread over 26 columns,
# only 57 of 226 rows are complete -> deleting rows is not an option
colSums(is.na(muni))
sum(complete.cases(muni))


# ---------------------------------------------------------------
# 2. Holdout split + CV folds
# ---------------------------------------------------------------
split <- initial_split(muni, strata = target, prop = 0.8)
train <- training(split); test <- testing(split)
folds <- vfold_cv(train, v = 5, strata = target)


# ---------------------------------------------------------------
# 3. Metrics (incl. Kaggle-style macro-F1)
# ---------------------------------------------------------------
# yardstick's f_meas for 2 classes = F1 of the FIRST class only.
# Kaggle averages the F1 of both classes -> own metric f1_macro.
# A class that is never predicted counts as F1 = 0 (as on Kaggle).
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

bal_accuracy2 <- metric_tweak("bal_accuracy2", bal_accuracy,
                              estimator = "macro_weighted")
metrics_set <- metric_set(yardstick::roc_auc, yardstick::accuracy,
                          yardstick::f_meas, bal_accuracy2, f1_macro)

runtimes <- tibble(classifier = character(), step = character(), seconds = numeric())
add_time <- function(rt, classifier, step, t) {
  bind_rows(rt, tibble(classifier = classifier, step = step, seconds = t[["elapsed"]]))
}

# 1-SE rule, same logic as Pedro's decision-tree code:
# best mean minus its std. error = cut-off; among all settings above the
# cut-off take the simplest one (order given in ...), ties -> higher mean
select_1se <- function(res, metric, ...) {
  tbl <- collect_metrics(res) %>% filter(.metric == metric)
  top <- tbl %>% slice_max(mean, n = 1, with_ties = FALSE)
  tbl %>% filter(mean >= top$mean - top$std_err) %>%
    arrange(..., desc(mean)) %>% slice(1)
}

# holdout vs CV for ONE finalised model, as in Pedro's code:
# 5-fold CV on the training data vs. one 80/20 holdout inside the training data
holdout_vs_cv <- function(wf, name) {
  t_cv <- system.time(res_cv <- fit_resamples(wf, folds, metrics = metrics_set))
  set.seed(123)
  ho <- mc_cv(train, prop = 0.8, strata = target, times = 1)
  t_ho <- system.time(res_ho <- fit_resamples(wf, ho, metrics = metrics_set))
  bind_rows(
    collect_metrics(res_cv) %>% mutate(configuration = "CV (5-fold)", seconds = t_cv[["elapsed"]]),
    collect_metrics(res_ho) %>% mutate(configuration = "Holdout", seconds = t_ho[["elapsed"]])
  ) %>%
    select(configuration, .metric, mean, std_err, seconds) %>%
    mutate(dataset = "municipality", classifier = name, .before = 1)
}

ctrl <- control_grid(save_pred = FALSE, verbose = TRUE)


# ---------------------------------------------------------------
# 4. kNN
# ---------------------------------------------------------------
# missing values -> median of the training data (learned inside each fold)
rec_knn <- recipe(target ~ ., data = train) |>
  step_impute_median(all_numeric_predictors()) |>
  step_zv(all_predictors()) |>
  step_normalize(all_numeric_predictors())

mod_knn <- nearest_neighbor(mode = "classification", neighbors = tune(),
                            weight_func = tune(), dist_power = tune()) |>
  set_engine("kknn")
wf_knn <- workflow() |> add_recipe(rec_knn) |> add_model(mod_knn)

# same searched values as primary_tumor/models.R (96 settings)
grid_knn <- tidyr::crossing(
  neighbors   = c(1, 3, 5, 7, 9, 11, 15, 21),
  weight_func = c("rectangular", "triangular", "gaussian"),
  dist_power  = c(0.1, 0.5, 1, 2)
)

t <- system.time(
  res_knn <- tune_grid(wf_knn, resamples = folds, grid = grid_knn,
                       metrics = metrics_set, control = ctrl))
runtimes <- add_time(runtimes, "kNN", "CV tuning (96 settings x 5 folds)", t)
write_csv(collect_metrics(res_knn), file.path(results_dir, "muni_knn_cv.csv"))

best_knn  <- select_1se(res_knn, select_metric, desc(neighbors))  # larger k = simpler
final_knn <- finalize_workflow(wf_knn, best_knn)
print(best_knn)

knn_hovcv <- holdout_vs_cv(final_knn, "kNN")

t <- system.time(last_knn <- last_fit(final_knn, split, metrics = metrics_set))
runtimes <- add_time(runtimes, "kNN", "final fit + test prediction", t)
collect_metrics(last_knn)
table(True = test$target, Predicted = collect_predictions(last_knn)$.pred_class)

# ---- 4b. Scaling experiment (plain kNN, class::knn) ---------------
# kknn always standardises internally, so for "without scaling" we use
# class::knn (no internal scaling) on the same folds, as for Venue.
rec_knn_raw <- recipe(target ~ ., data = train) |>
  step_impute_median(all_numeric_predictors()) |>
  step_zv(all_predictors())                       # NO normalisation

plain_knn_cv <- function(rec, label, k_values = c(1, 3, 5, 7, 9, 11, 15, 21)) {
  out <- list()
  for (j in seq_len(nrow(folds))) {
    p   <- prep(rec, training = analysis(folds$splits[[j]]))
    xtr <- bake(p, analysis(folds$splits[[j]]))
    xva <- bake(p, assessment(folds$splits[[j]]))
    for (k in k_values) {
      pred <- class::knn(as.matrix(select(xtr, -target)),
                         as.matrix(select(xva, -target)), cl = xtr$target, k = k)
      out[[length(out) + 1]] <- tibble(
        scaling = label, neighbors = k, fold = j,
        accuracy = mean(pred == xva$target),
        f1_macro = f1_macro_vec(xva$target, pred))
    }
  }
  bind_rows(out)
}
set.seed(42)
t <- system.time(knn_scaling_raw <- bind_rows(
  plain_knn_cv(rec_knn,     "normalised"),
  plain_knn_cv(rec_knn_raw, "none")))
runtimes <- add_time(runtimes, "kNN (class::knn)", "scaling experiment", t)

knn_scaling <- knn_scaling_raw %>%
  tidyr::pivot_longer(c(accuracy, f1_macro), names_to = "metric") %>%
  group_by(scaling, neighbors, metric) %>%
  summarise(mean = mean(value), std_err = sd(value) / sqrt(n()), .groups = "drop")
print(knn_scaling, n = Inf)
write_csv(knn_scaling, file.path(results_dir, "muni_knn_scaling.csv"))

ggplot(knn_scaling, aes(neighbors, mean, colour = scaling)) +
  geom_line() + geom_point() + facet_wrap(~ metric) +
  labs(x = "k (neighbours)", y = "5-fold CV mean",
       title = "Municipality Growth - plain kNN with and without scaling")
ggsave(file.path(results_dir, "muni_knn_scaling.png"), width = 8, height = 4)


# ---------------------------------------------------------------
# 5. Decision tree
# ---------------------------------------------------------------
# rpart handles missing values itself (surrogate splits) and needs no scaling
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
write_csv(collect_metrics(res_tree), file.path(results_dir, "muni_tree_cv.csv"))

best_tree  <- select_1se(res_tree, select_metric, tree_depth)   # shallower = simpler
final_tree <- finalize_workflow(wf_tree, best_tree)
print(best_tree)

tree_hovcv <- holdout_vs_cv(final_tree, "Decision tree")

t <- system.time(last_tree <- last_fit(final_tree, split, metrics = metrics_set))
runtimes <- add_time(runtimes, "Decision tree", "final fit + test prediction", t)
collect_metrics(last_tree)
table(True = test$target, Predicted = collect_predictions(last_tree)$.pred_class)


# ---------------------------------------------------------------
# 6. Naive Bayes (continuous features, kernel density estimates)
# ---------------------------------------------------------------
# PLACEHOLDER GRID - align with Pedro's naive_Bayes values once on git.
# smoothness = bandwidth of the kernel density (larger = smoother),
# Laplace    = Laplace correction (only matters for categorical features)
rec_nb <- recipe(target ~ ., data = train) |>
  step_impute_median(all_numeric_predictors())

mod_nb <- naive_Bayes(smoothness = tune(), Laplace = tune()) |>
  set_engine("naivebayes") |> set_mode("classification")
wf_nb <- workflow() |> add_recipe(rec_nb) |> add_model(mod_nb)

grid_nb <- tidyr::crossing(smoothness = c(0.5, 0.75, 1, 1.5, 2, 3),
                           Laplace    = c(0, 0.5, 1, 2))

t <- system.time(
  res_nb <- tune_grid(wf_nb, resamples = folds, grid = grid_nb,
                      metrics = metrics_set, control = ctrl))
runtimes <- add_time(runtimes, "Naive Bayes", "CV tuning (24 settings x 5 folds)", t)
write_csv(collect_metrics(res_nb), file.path(results_dir, "muni_nb_cv.csv"))

best_nb  <- select_1se(res_nb, select_metric, desc(smoothness))  # smoother = simpler
final_nb <- finalize_workflow(wf_nb, best_nb)
print(best_nb)

nb_hovcv <- holdout_vs_cv(final_nb, "Naive Bayes")

t <- system.time(last_nb <- last_fit(final_nb, split, metrics = metrics_set))
runtimes <- add_time(runtimes, "Naive Bayes", "final fit + test prediction", t)
collect_metrics(last_nb)
table(True = test$target, Predicted = collect_predictions(last_nb)$.pred_class)


# ---------------------------------------------------------------
# 7. Summary tables + saveRDS
# ---------------------------------------------------------------
hovcv_all <- bind_rows(knn_hovcv, tree_hovcv, nb_hovcv)
print(hovcv_all, n = Inf)
write_csv(hovcv_all, file.path(results_dir, "muni_holdout_vs_cv.csv"))

test_all <- bind_rows(
  collect_metrics(last_knn)  %>% mutate(classifier = "kNN"),
  collect_metrics(last_tree) %>% mutate(classifier = "Decision tree"),
  collect_metrics(last_nb)   %>% mutate(classifier = "Naive Bayes")) %>%
  select(classifier, .metric, test = .estimate)
print(test_all, n = Inf)
write_csv(test_all, file.path(results_dir, "muni_test_metrics.csv"))
write_csv(runtimes, file.path(results_dir, "muni_runtimes.csv"))

best_settings <- list(knn = best_knn, tree = best_tree, nb = best_nb)
print(best_settings)

saveRDS(res_knn,       file.path(results_dir, "muni_knn_grid.rds"))
saveRDS(last_knn,      file.path(results_dir, "muni_knn_final.rds"))
saveRDS(res_tree,      file.path(results_dir, "muni_tree_grid.rds"))
saveRDS(last_tree,     file.path(results_dir, "muni_tree_final.rds"))
saveRDS(res_nb,        file.path(results_dir, "muni_nb_grid.rds"))
saveRDS(last_nb,       file.path(results_dir, "muni_nb_final.rds"))
saveRDS(knn_scaling,   file.path(results_dir, "muni_knn_scaling.rds"))
saveRDS(hovcv_all,     file.path(results_dir, "muni_holdout_vs_cv.rds"))
saveRDS(test_all,      file.path(results_dir, "muni_test_metrics.rds"))
saveRDS(runtimes,      file.path(results_dir, "muni_runtimes.rds"))
saveRDS(best_settings, file.path(results_dir, "muni_best_settings.rds"))


# ---------------------------------------------------------------
# 8. Kaggle submissions: refit on ALL labelled data, predict test file
# ---------------------------------------------------------------
write_submission <- function(fit, file) {
  pred <- predict(fit, kaggle)$.pred_class
  write_csv(tibble(ID = kaggle_ids, class = pred), file.path(results_dir, file))
  print(table(pred))   # sanity check: both classes should appear
}
write_submission(fit(final_knn,  data = muni), "muni_submission_knn.csv")
write_submission(fit(final_tree, data = muni), "muni_submission_tree.csv")
write_submission(fit(final_nb,   data = muni), "muni_submission_nb.csv")

sessionInfo()
