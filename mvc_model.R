#MVC Pipeline Logistic Regression Model used to create predictions


#Load necessary packages
library(arrow)
library(aws.s3)
library(readr)
library(dplyr)
library(caret)  # For modeling
library(pROC)   # For ROC curves
library(tidymodels)
library(rsample)
library(recipes)
#added to allow for fixing class imbalance ----- test with rebuild and run in docker
library(themis)

#check credentials during set up
#Sys.setenv("AWS_PROFILE" = "default")
#Sys.getenv("AWS_ACCESS_KEY_ID")
#Sys.getenv("AWS_SECRET_ACCESS_KEY")
#Sys.getenv("AWS_SESSION_TOKEN")
#Sys.getenv("AWS_PROFILE")

aws.s3::get_bucket("dacss690mvc", region = "us-east-2")

# R script for logisitic regression model of NYPD MVC Dataset
#Need to pull data from s3 bucket dacss690mvc

bucket <- "dacss690mvc"

#train
object_key <- "train_data/model_train.parquet"
tmp_file <- tempfile(fileext = ".parquet")

save_object(
    object = object_key,
    bucket = bucket,
    file = tmp_file,
    use_https = TRUE,
    region = "us-east-2"
)


#read train df
model_train <- arrow::read_parquet(tmp_file)

#head(model_train)

#test
object_key <- "test_data/model_test.parquet"
tmp_file <- tempfile(fileext = ".parquet")

save_object(
    object = object_key,
    bucket = bucket,
    file = tmp_file,
    use_https = TRUE,
    region = "us-east-2"
)


#read test df
model_test <- arrow::read_parquet(tmp_file)

#head(model_test)

# Convert year to numeric to allow for years not previously seen in train set
model_train <- model_train |> 
    mutate(year = as.numeric(as.character(year)))
model_test <- model_test |> 
    mutate(year = as.numeric(as.character(year)))

#5 fold cv
set.seed(756)
mvc_folds <- vfold_cv(model_train, v = 5)

#Recipe and model
#mvc_mod_rec <- recipe(injury_occurred ~ ., data = model_train)

mvc_mod_rec <- recipe(injury_occurred ~ ., data = model_train) |>
    step_mutate(injury_occurred = factor(injury_occurred, levels = c("No", "Yes")))


#set the engine
logreg_mod <- logistic_reg() |> set_engine("glm")

#Workflow
mvc_wflow <- workflow() |> 
    add_model(logreg_mod) |> 
    add_recipe(mvc_mod_rec)

#Fit model with cv
mvc_cv_results <- mvc_wflow |> 
    fit_resamples(
        resamples = mvc_folds,
        metrics = metric_set(f_meas, accuracy, roc_auc),
        control = control_resamples(save_pred = TRUE)
    )

# View cv metrics
collect_metrics(mvc_cv_results)

# View F1 scores across all folds
mvc_cv_results |> 
    collect_metrics() |> 
    filter(.metric == "f_meas")

# Fit final model on full training set
mvc_fit <- mvc_wflow |> fit(data = model_train)

# Evaluate on test set
mvc_aug <- augment(mvc_fit, new_data = model_test)

# Get F1 score on test set
mvc_aug |>
    f_meas(truth = injury_occurred, estimate = .pred_class)

# Create confusion matrix
cm <- mvc_aug |>
    conf_mat(truth = injury_occurred, estimate = .pred_class)

# View the matrix
cm

mvc_aug <- mvc_aug |>
    mutate(
        .pred_class = factor(.pred_class),
        injury_occurred = factor(injury_occurred)
    )
# 1. Cross-validated metrics
cv_metrics <- mvc_cv_results |>
    collect_metrics()

cv_f1 <- cv_metrics |>
    filter(.metric == "f_meas") |>
    summarise(mean_f1 = mean(mean)) |>
    pull(mean_f1)

# 2. Test-set predicted results
#mvc_aug <- augment(mvc_fit, new_data = model_test)

mvc_aug <- augment(mvc_fit, new_data = model_test) |>
    mutate(
        injury_occurred = factor(injury_occurred, levels = c("No", "Yes")),
        .pred_class = factor(.pred_class, levels = c("No", "Yes"))
    )


test_f1 <- mvc_aug |>
    f_meas(truth = injury_occurred, estimate = .pred_class) |>
    pull(.estimate)

test_accuracy <- mvc_aug |>
    accuracy(truth = injury_occurred, estimate = .pred_class) |>
    pull(.estimate)


test_precision <- mvc_aug |> 
    yardstick::precision(truth = injury_occurred, estimate = .pred_class) |> 
    pull(.estimate)


test_recall <- mvc_aug |>
    yardstick::precision(truth = injury_occurred, estimate = .pred_class) |>
    pull(.estimate)


cm <- mvc_aug |>
    conf_mat(truth = injury_occurred, estimate = .pred_class)

#metrics table for upload
metrics <- tibble(
    timestamp = Sys.time(),
    cv_f1 = cv_f1,
    test_f1 = test_f1,
    test_accuracy = test_accuracy,
    test_precision = test_precision,
    test_recall = test_recall,
    tn = cm$table[1,1],
    fp = cm$table[1,2],
    fn = cm$table[2,1],
    tp = cm$table[2,2]
)

#save and upload

tmp_file <- tempfile(fileext = ".csv")
write.csv(metrics, tmp_file, row.names = FALSE)


#add version
key <- paste0(
    "metrics/metrics_",
    format(Sys.time(), "%Y%m%d_%H%M%S"),
    ".csv"
)

put_object(file = tmp_file, object = key, bucket = "dacss690mvc", region = "us-east-2")

