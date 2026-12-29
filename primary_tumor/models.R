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

#loading
tumorData <- read_csv("data/primary-tumor.data", col_names = FALSE)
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
  roc_auc,
  accuracy,
  f_meas,
  bal_accuracy2
)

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

withVsWithoutPreprocessing <- function(dataset, classifier, with, without, model, 
                                       hp = 3, preprocessing = "", default="with"){
  hyperparameters <- colnames(model)[1:hp]
  if (default == "without"){
    aux <- with |> collect_metrics() |> 
      mutate(configuration = paste("With", preprocessing), .before=1) |> 
      select(-c(`.config`, n))
    aux2 <- without |> collect_metrics()
    c = 1
    for (i in hyperparameters){
      aux2 %<>% filter(eval(parse(text=i))==as.vector(model[1,c]))
      c = c+1
    }
    aux2 %<>% mutate(configuration = paste("Without", preprocessing), .before=1)
    to_return <- aux2 %>% select(configuration, .metric, .estimator, mean, std_err) |> 
      bind_rows(aux) |> 
      mutate(dataset = dataset, classifier = classifier, .before=1)
  } else if (default == "with") {
    aux <- without |> collect_metrics() |> 
      mutate(configuration = paste("Without", preprocessing), .before=1) |> 
      select(-c(`.config`, n))
    aux2 <- without |> collect_metrics()
    c=1
    for (i in hyperparameters){
      aux2 %<>% filter(eval(parse(text=i))==as.vector(model[1,c]))
      c = c+1
    }
    aux2 %<>% mutate(configuration = paste("With", preprocessing), .before=1)
    to_return <- aux2 %>% select(configuration, .metric, .estimator, mean, std_err) |> 
      bind_rows(aux) |> 
      mutate(dataset = dataset, classifier = classifier, .before=1)
  } else {stop("default should be with or without")}
  to_return
}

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

#I select the best model here, because it's already the less complex
selected_knn <- select_best(res_knn, metric = "bal_accuracy2")
selected_knn # 21, rectangular, 0.1

wf_final <- finalize_workflow(wf_knn, selected_knn)

# with vs without oversampling
rec_knn_with_smote <- recipe(target ~ ., data = train) |>
  step_zv() |>
  step_impute_mode(all_nominal_predictors()) |>
  step_novel(all_nominal_predictors()) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |> 
  step_smote(target, over_ratio = 1, neighbors = 1)
  
wf_knn %<>% update_recipe(rec_knn_with_smote) %>% finalize_workflow(selected_knn)

res_knn_with_smote <- fit_resamples(wf_knn, resamples = folds, metrics = metrics_bin)

preprocess_compared <- withVsWithoutPreprocessing("primary_tumor", "kNN", res_knn_with_smote, 
                                                  res_knn, selected_knn, 3, "oversampling", "without")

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
table(True= test$target, Predicted= lf[[5]][[1]]$`.pred_class`)

knn_metrics <- collect_metrics(lf)
print(knn_metrics)
write_csv(knn_metrics, "pt_knn_test_metrics.csv")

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

#this does not work, so I changed for the code below, after investigation above
#select_by_one_std_err(res_knn, metric = "bal_accuracy2", desc(neighbors))

best_tbl <- collect_metrics(res_tree) |> filter(.metric == "bal_accuracy2")
top_row  <- best_tbl |> slice_max(mean, n = 1)
cutoff   <- top_row$mean - top_row$std_err

selected_tree <- best_tbl |>
  filter(mean >= cutoff) |>
  arrange(tree_depth, desc(mean)) |>
  slice(1)
selected_tree # 0.0001, 5, 5

wf_final <- finalize_workflow(wf_tree, selected_tree)

# with vs without oversampling
rec_tree_with_upsample <- recipe(target ~ ., data = train) |>
  step_zv() |>
  step_novel(all_nominal_predictors()) |> 
  step_upsample(target, over_ratio = 1)

wf_tree %<>% update_recipe(rec_tree_with_upsample) %>% finalize_workflow(selected_tree)

res_tree_with_upsample <- fit_resamples(wf_tree, resamples = folds, metrics = metrics_bin)

preprocess_compared2 <- withVsWithoutPreprocessing("primary_tumor", "Decision Tree", 
                                                  res_tree_with_upsample, res_tree, 
                                                  selected_tree, 3, "oversampling", "without")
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
write_csv(tree_metrics, "pt_tree_test_metrics.csv")

#confusion matrix
table(True= test$target, Predicted= last_tree[[5]][[1]]$`.pred_class`)

final_workflow_fit <- extract_workflow(last_tree)
final_tree_fit <- extract_fit_engine(final_workflow_fit)

pdf("minha_arvore_alta_res.pdf", width = 11, height = 5)
rpart.plot(final_tree_fit, type=0, cex=.7, extra=0, roundint=FALSE, box.palette = 0)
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
