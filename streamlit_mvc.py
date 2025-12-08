"""
Docstring for streamlit_mvc
This file takes our mvc results down from the S3 bucket and creates a simple visualization of the metrics
Ideally, I'd like to add fields that allow for a user to make a prediction using the model - future iteration


"""
#needed packages
import boto3
import pandas as pd
import streamlit as st
import json
import io
#s3 bucket
BUCKET = "dacss690mvc"
METRICS_PREFIX = "metrics/"

s3 = boto3.client("s3")
#title
st.title("MVC Model Metrics Dashboard")
st.subheader("Patrick McGrath")
st.subheader("DACSS 690 Final Project")
st.subheader("Files found at: https://github.com/pmcgrath92/MVC_Injury_prediction")#link to github for project

#List out all metrics from R model
def list_metric_files():
    response = s3.list_objects_v2(Bucket=BUCKET, Prefix=METRICS_PREFIX)
    files = [item["Key"] for item in response.get("Contents", []) if item["Key"].endswith(".csv")]
    return files


metric_files = list_metric_files()

#handle errors
if not metric_files:
    st.error("No metric files found in S3.")
else:
    selected = st.selectbox("Choose a metrics version:", metric_files)

    #Load the chosen selected metrics file, ability to choose if one fails
    obj = s3.get_object(Bucket=BUCKET, Key=selected)
    df = pd.read_csv(io.BytesIO(obj["Body"].read()))

    st.subheader("Metrics")
    st.dataframe(df)

    # display key metrics
    st.subheader("Model Performance Metrics")
    st.metric("CV F1", f"{df['cv_f1'].iloc[0]:.3f}")
    st.metric("Test F1", f"{df['test_f1'].iloc[0]:.3f}")
    st.metric("Test Accuracy", f"{df['test_accuracy'].iloc[0]:.3f}")
    st.metric("Precision", f"{df['test_precision'].iloc[0]:.3f}")
    st.metric("Recall", f"{df['test_recall'].iloc[0]:.3f}")

    #cm
    st.subheader("Confusion Matrix for MVC Model")

    cm_df = pd.DataFrame({
        "Predicted Negative": [df['tn'].iloc[0], df['fp'].iloc[0]],
        "Predicted Positive": [df['fn'].iloc[0], df['tp'].iloc[0]]
    }, index=["Actual Negative", "Actual Positive"])

    st.dataframe(cm_df)


#run by entering streamlit run c:/Users/Administrator/Desktop/DACSS690A/streamlit_mvc.py into cmd