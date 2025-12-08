# NYC MVC Injury Prediction Pipeline
#Patrick McGrath
#DACSS690 Data Engineering
A data pipeline for predicting injuries in NYC motor vehicle collisions using logistic regression.

## Overview

This pipeline:
1. Extracts collision data from NYC Open Data API and population data from GitHub
2. Preprocesses and engineers features for modeling
3. Uploads training and test datasets to AWS S3
4. Trains a logistic regression model in R
5. Provides a Streamlit dashboard to view model metrics

## Project Structure

```
mvc-pipeline/
├── run_all.py                      # Main pipeline orchestrator
├── test_full_preprocess_script.py  # Data extraction and preprocessing
├── mvc_model.R                     # R model training script
├── streamlit_mvc.py                # Streamlit metrics dashboard
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Requirements

### Python
- **Version:** Python 3.8 or higher
- **Packages:** See `requirements.txt`

### R  
- **Version:** R 4.0 or higher (tested with R 4.4.1)
- **Packages:** See `install_r_packages.R`
  - `caret` - Model training and cross-validation
  - `pROC` - ROC curve analysis
  - `aws.s3` - S3 integration for R
  - `parquet` - Reading parquet files (auto-installed with dependencies)

### AWS
- AWS account with S3 access
- Configured AWS credentials

### System
- Sufficient disk space for data (~500MB for 50k records)
- Internet connection for API access

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install R and Required Packages

**Using the install script:**
```bash
Rscript install_r_packages.R
```


### 3. Configure AWS

```bash
aws configure
# Enter your AWS Access Key ID
# Enter your AWS Secret Access Key
# Enter your default region (e.g., us-east-1)
```

#### Build and Run via Docker

```bash
# Build image
docker build -t mvc-pipeline .

# Run pipeline
docker run -v $(pwd):/data mvc-pipeline
```


### Run the Complete Pipeline

```bash
python run_all.py
```

This will:
1. Extract and preprocess collision data (default: 50,000 records)
2. Upload training and test datasets to S3 bucket `dacss690mvc`
3. Train the logistic regression model in R
4. Upload model metrics to S3
5. Launch the Streamlit dashboard
## Pipeline Details

### Stage 1: Data Extraction & Preprocessing

**Script:** `test_full_preprocess_script.py`

**Inputs:**
- NYC Open Data API: Motor Vehicle Collisions dataset
- GitHub: NYC population data by borough

**Outputs:**
- `model_train.parquet` → S3: `s3://dacss690mvc/train_data/`
- `model_test.parquet` → S3: `s3://dacss690mvc/test_data/`

**Features Created for Modeling:**
- Time features: hour, day of week, month, year, time of day, weekend indicator
- Location features: borough, bridge/tunnel/parkway indicators, population
- Vehicle/incident features: vehicle type, contributing factors, pedestrian/cyclist involvement
- Target variable: injury_occurred (Yes/No)

**Train/Test Split:**
- Temporal split by year (~70% train, ~30% test)

### Stage 2: Model Training

**Script:** `mvc_model.R`

**Model:** Logistic Regression with 5-fold cross-validation

**Outputs to S3:**
- Model metrics CSV: `s3://dacss690mvc/metrics/`

**Metrics Calculated:**
- CV F1 Score
- Test F1 Score, Accuracy, Precision, Recall
- Confusion Matrix (TP, TN, FP, FN)

### Stage 3: Dashboard

**Script:** `streamlit_mvc.py`

**Features:**
- View all metrics versions from S3
- Display model performance metrics
- Show confusion matrix

**Access:** `http://localhost:8501`

## Data Configuration

Adjust the number of records fetched from the API:

In `test_full_preprocess_script.py`:
```python
data_limit = 50000  # Change to desired number of records or based on computing power
```

## AWS S3 Structure

```
s3://dacss690mvc/
├── train_data/
│   └── model_train.parquet
├── test_data/
│   └── model_test.parquet
└── metrics/
    └── model_metrics_TIMESTAMP.csv
```
## Logs

Pipeline execution logs are saved to:
```
pipeline.log
```

## Model Performance

Expected metrics (may vary by data):
- Test F1 Score: ~0.65-0.75
- Test Accuracy: ~0.70-0.80
- Precision: ~0.60-0.70
- Recall: ~0.70-0.80

## Future Enhancements

Potential improvements:
- Add more sophisticated models (Random Forest, XGBoost)
- Improve modeling to more adequately handle class imbalance
- Automated scheduling (cron jobs)
- Email alerts for model performance
- Interactive prediction form in streamlit dashboard
