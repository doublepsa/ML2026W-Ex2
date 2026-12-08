#libraries
library(readr)
library(dplyr)
library(magrittr)
library(scales)
library(tidymodels)
library(forcats)
library(rpart.plot)
library(bnclassify)
library(ggplot2)
library(tictoc)

#loading
tumorData <- read_csv("primary-tumor.data", col_names = FALSE)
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
                 "cervix uteri", "vagina", "breast") #22, but there are 21 levels on target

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

#5-fold CV and metrics
set.seed(42)
split <- initial_split(tumorData, strata = target, prop = 0.8)
train <- training(split); test <- testing(split)
folds <- vfold_cv(train, v = 5, strata = target)

bal_accuracy2 = metric_tweak("bal_accuracy2", bal_accuracy, 
                             estimator="macro_weighted")
metrics_bin <- metric_set(
  yardstick::roc_auc,
  yardstick::accuracy,
  yardstick::f_meas,
  bal_accuracy2
)

####kNN####

rec_knn <- recipe(target ~ ., data = train) |>
  step_zv() |>
  step_impute_mode(all_nominal_predictors()) |>
  step_novel(all_nominal_predictors()) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

mod_knn <- nearest_neighbor(
  mode = "classification",
  neighbors = tune(), weight_func = tune(), dist_power = tune()
) |> set_engine("kknn")

wf_knn <- workflow() |> add_recipe(rec_knn) |> add_model(mod_knn)

tiny_grid <- tidyr::crossing(
  neighbors   = 1:20,
  weight_func = c("rectangular","triangular", "inv", "gaussian"),
  dist_power  = 1:2
)

options(tidymodels.dark = TRUE)
ctrl <- control_grid(save_pred = TRUE, save_workflow = TRUE, verbose = TRUE)

res_knn <- tune_grid(
  wf_knn, resamples = folds, grid = tiny_grid,
  metrics = metrics_bin, control = ctrl
)
autoplot(res_knn)

metrics_knn <- collect_metrics(res_knn)
show_best(res_knn, metric = "roc_auc", n = 5)
show_best(res_knn, metric = "f_meas", n = 5)
show_best(res_knn, metric = "bal_accuracy2", n = 5)
show_best(res_knn, metric = "accuracy", n = 5)
show_best(res_knn, metric = "roc_auc", n = 10)

select_by_one_std_err(res_knn, metric = "roc_auc", desc(neighbors))
select_by_one_std_err(res_knn, metric = "f_meas", desc(neighbors))
select_by_one_std_err(res_knn, metric = "bal_accuracy2", desc(neighbors))
select_by_one_std_err(res_knn, metric = "accuracy", desc(neighbors))
#every metric agree on the best model

best_knn <- select_by_one_std_err(res_knn, metric = "accuracy", desc(neighbors))

final_knn <- finalize_workflow(wf_knn, best_knn)

lf <- try(last_fit(final_knn, split, metrics = metrics_bin), silent = TRUE)

#confusion matrix
table(True= test$target, Predicted= lf[[5]][[1]]$`.pred_class`)

if (!inherits(lf, "try-error")) {
  knn_metrics <- collect_metrics(lf)
  print(knn_metrics)
  write_csv(knn_metrics, "Exercise 1/pt_knn_test_metrics.csv")
} else {
  
  # manual fallback
  
  fit_knn <- fit(final_knn, data = train)
  pr  <- predict(fit_knn, test, type = "prob")
  cl  <- predict(fit_knn, test, type = "class")
  eval <- bind_cols(test %>% select(target), pr, cl)
  
  quick <- bind_rows(
    roc_auc(eval, truth = target, !!!syms(names(eval[-c(1,18)]))),
    accuracy(eval, truth = target, estimate = .pred_class),
    f_meas(eval, truth = target, estimate = .pred_class),
    bal_accuracy(eval, truth = target, estimate = .pred_class)
  )
  print(quick)
  write_csv(quick, "Exercise 1/pt_knn_test_metrics.csv")
}

####Decision Tree####
rec_tree <- recipe(target ~ ., data = train) |>
  step_zv() |>
  step_novel(all_nominal_predictors())

mod_tree <- decision_tree(
  cost_complexity = tune(),
  tree_depth     = tune(),
  min_n          = tune()
) |>
  set_engine("rpart") |>
  set_mode("classification")

wf_tree <- workflow() |> add_recipe(rec_tree) |> add_model(mod_tree)

grid_tree <- grid_regular(
  cost_complexity(range = c(-4, 0)),
  tree_depth(range = c(3L, 17L)),
  min_n(range = c(5L, 40L)),
  levels = c(6, 6, 8)
)

options(tidymodels.dark = TRUE)
ctrl <- tune::control_grid(save_pred = TRUE, save_workflow = TRUE, verbose = TRUE)

res_tree <- tune::tune_grid(wf_tree, resamples = folds, grid = grid_tree, 
                            metrics = metrics_bin, control = ctrl)
autoplot(res_tree)

metrics_tree <- collect_metrics(res_tree)
show_best(res_tree, metric = "roc_auc", n = 5)
show_best(res_tree, metric = "f_meas", n = 5)
show_best(res_tree, metric = "bal_accuracy2", n = 5)
show_best(res_tree, metric = "accuracy", n = 5)
#the metrics don't agree

select_by_one_std_err(res_tree, metric = "roc_auc", tree_depth)
select_by_one_std_err(res_tree, metric = "f_meas", tree_depth)
select_by_one_std_err(res_tree, metric = "bal_accuracy2", tree_depth)
select_by_one_std_err(res_tree, metric = "accuracy", tree_depth)
#as 3 metrics agree on one given model

best_tree <- select_by_one_std_err(res_tree, metric = "roc_auc", tree_depth)
final_tree <- finalize_workflow(wf_tree, best_tree)

last_tree    <- last_fit(final_tree, split, metrics = metrics_bin)
tree_metrics <- collect_metrics(last_tree)
print(tree_metrics)
readr::write_csv(tree_metrics, "Exercise 1/pt_tree_test_metrics.csv")

#confusion matrix
table(True= test$target, Predicted= last_tree[[5]][[1]]$`.pred_class`)

final_workflow_fit <- extract_workflow(last_tree)
final_tree_fit <- extract_fit_engine(final_workflow_fit)

jpeg("minha_arvore_alta_res.jpeg", 
    width = 1200,  
    height = 800,
    quality = 100)
rpart.plot(final_tree_fit, type=0, cex=0.6, extra=0)
dev.off()

####BN####

smooth_values = c(0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5, 10)

results <- list()

#  fit TAN (fallback NB) and evaluate
bn_model <- try(tan_cl("target", train), silent = TRUE)
if (inherits(bn_model, "try-error")) bn_model <- nb("target", tr)

for (i in 1:length(smooth_values)) {
  partial_results <- list()
  for (j in 1:nrow(folds)) {
    df <- train[folds[[1]][[j]][["in_id"]],]
    val <- train[-folds[[1]][[j]][["in_id"]],]
    bn_fit <- lp(bn_model, df, smooth = smooth_values[i])
    pr     <- predict(bn_fit, val, prob = T)
    pred   <- predict(bn_fit, val, prob = F)
    cv_eval <- data.frame(target = val$target, .pred_class = pred, pr)
    
    partial_results[[j]] <- bind_rows(
      yardstick::accuracy(cv_eval, truth = target, estimate = .pred_class),
      f_meas(cv_eval, truth = target, estimate = .pred_class),
      bal_accuracy2(cv_eval, truth = target, estimate = .pred_class),
      roc_auc(cv_eval, truth = target, !!!syms(names(cv_eval[-c(1,2)])))
    )
    partial_results[[j]] %<>% mutate(fold=j)
  }
  partial_df <- bind_rows(!!!partial_results)
  results[[i]] <- partial_df |> group_by(.metric) |> 
    summarise(std_err = sd(.estimate)/sqrt(n()),
              .estimate = mean(.estimate)) |> 
    mutate(smooth=smooth_values[i])
}
metrics_bn <- bind_rows(!!!results)

metrics_bn |> filter(.metric == "roc_auc") |> arrange(desc(.estimate)) |> 
  slice_head(n = 3)
metrics_bn |> filter(.metric == "f_meas") |> arrange(desc(.estimate)) |> 
  slice_head(n = 3)
metrics_bn |> filter(.metric == "bal_accuracy2") |> arrange(desc(.estimate)) |> 
  slice_head(n = 3)
metrics_bn |> filter(.metric == "accuracy") |> arrange(desc(.estimate)) |> 
  slice_head(n = 3)
#chose 0.1, less std_error and good performance

#final model
final_bn <- lp(bn_model, train, smooth = 0.1)
pr     <- predict(final_bn, test, prob = T)
pred   <- predict(final_bn, test, prob = F)

bn_eval <- data.frame(target = test$target, .pred_class = pred, pr)

bn_metrics <- bind_rows(
  yardstick::accuracy(bn_eval, truth = target, estimate = .pred_class),
  f_meas(bn_eval, truth = target, estimate = .pred_class),
  bal_accuracy2(bn_eval, truth = target, estimate = .pred_class),
  roc_auc(bn_eval, truth = target, !!!syms(names(bn_eval[-c(1,2)])))
)
print(bn_metrics)
write_csv(bn_metrics, "Exercise 1/pt_bn_test_metrics.csv")

#confusion matrix
table(True= test$target, Predicted= pred)

ggplot(aes(x=smooth, y=.estimate, color = .metric), data = metrics_bn) +
  geom_line()+
  geom_point()
