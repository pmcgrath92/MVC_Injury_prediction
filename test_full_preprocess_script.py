
"""
MVC Pipeline Preprocess Script
Patrick McGrath
DACSS690A Final ETL Project

The purpose of this script is to pull the needed data from the NYPD database and the CSV on github with population data
This is then uploaded to s3
I have an R script that then pulls the two sets (train and test) and fits it to a logisitc regression model.
The results are then uploaded to the s3 bucket
A visualization can then be viewed via a streamlit script

"""
#import needed packaes
import pandas as pd
import boto3
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sodapy import Socrata
import warnings
warnings.filterwarnings('ignore')

#population data - hand written csv based upon researched statistics
url = "https://github.com/pmcgrath92/MVC_Injury_prediction/raw/refs/heads/main/ny_total_pop_decades.xlsx"
pop_df = pd.read_excel(url)

pop_df_2020 = pop_df[pop_df['year'] == 2020]
pop_df_2020['staten_island'] = pop_df_2020['staten_isand']
pop_df_2020.columns.drop('staten_isand')


pop_df_2020["avg_population"] = pop_df_2020[
    ["bronx", "brooklyn", "manhattan", "queens", "staten_island"]
].mean(axis=1)



#Import data directly from NYC Open Data API
client = Socrata("data.cityofnewyork.us", None)
data_limit = 50000# number of records -- can be expanded
results = client.get("h9gi-nx95", limit=data_limit)
df = pd.DataFrame.from_records(results)


#is_bridge, is_tunnel, is_parkway - solves issue of borough being NA
df["street_lower"] = df["on_street_name"].str.lower().fillna("")

df["is_bridge"] = df["street_lower"].str.contains("bridge", regex=False).astype(int)
df["is_express_parkway"] = df["street_lower"].str.contains("expressway|parkway", regex=True).astype(int)
df["is_tunnel"] = df["street_lower"].str.contains("tunnel", regex=False).astype(int)




df_1 = df.drop(columns=[
    "zip_code", "latitude", "longitude", "location",
    "on_street_name", "cross_street_name", "off_street_name",
    "collision_id", "street_lower"
], errors="ignore")

# Unspecified for NAs in contributing factors
df_2 = df_1.copy()
df_2["contributing_factor_vehicle_1"] = df_2["contributing_factor_vehicle_1"].fillna("Unspecified")
df_2["borough"] = df_2["borough"].fillna("Other")


# Convert crash date to datetime

df_3 = df_2.copy()
# format="%m/%d/%Y",
df_3["date_of_mvc"] = pd.to_datetime(df_3["crash_date"], errors="coerce")
df_3 = df_3.drop(columns=["crash_date"])

df_3["crash_time"] = df_3["crash_time"].astype(str)

def parse_hms(x):
    try:
        return pd.to_timedelta(x + ":00") #add seconds
    except:
        return pd.NaT

df_3["time_of_mvc"] = df_3["crash_time"].apply(parse_hms)

#Drop rows where number of persons/pedestrians/cyclist/motorist injured = NA
df_3 = df_3.dropna(subset=['number_of_persons_injured', 'number_of_persons_killed',
                           'number_of_pedestrians_injured', 'number_of_pedestrians_killed',
                           'number_of_motorist_injured', 'number_of_motorist_killed',
                           'number_of_cyclist_injured', 'number_of_cyclist_killed',])


#convert number of persons/pedestrains/cyclist/motorists injured/killed to numeric
#persons

df_3["number_of_persons_injured"] = df_3["number_of_persons_injured"].astype(int)
df_3["number_of_persons_killed"] = df_3["number_of_persons_killed"].astype(int)
#pedestrians
df_3["number_of_pedestrians_injured"] = df_3["number_of_pedestrians_injured"].astype(int)
df_3["number_of_pedestrians_killed"] = df_3["number_of_pedestrians_killed"].astype(int)
#cyclist
df_3["number_of_cyclist_injured"] = df_3["number_of_cyclist_injured"].astype(int)
df_3["number_of_cyclist_killed"] = df_3["number_of_cyclist_killed"].astype(int)
#motorist
df_3["number_of_motorist_injured"] = df_3["number_of_motorist_injured"].astype(int)
df_3["number_of_motorist_killed"] = df_3["number_of_motorist_killed"].astype(int)


# Drop unused vehicle/factor columns - most are missing data anyways

drop_cols = [
    "contributing_factor_vehicle_2", "contributing_factor_vehicle_3",
    "contributing_factor_vehicle_14", "contributing_factor_vehicle_15",
    "vehicle_type_code_2", "vehicle_type_code_3",
    "vehicle_type_code_4", "vehicle_type_code_5",
    "time_of_mvc"
]

df_4 = df_3.drop(columns=drop_cols, errors="ignore")
df_4["vehicle_type_code1"] = df_4["vehicle_type_code1"].fillna("Unknown")


# Create target variable: injury occurred, grouping together injury and death - death is less than 1% so bundle

df_model = df_4.copy()
df_model["injury_occurred"] = np.where(
    (df_model["number_of_persons_injured"] > 0) | 
    (df_model["number_of_persons_killed"] > 0),
    "Yes", "No"
)


# Time and date features

#df_model["hour"] = df_model["crash_time"].str.slice(0, 2).astype(float)
df_model["hour"] = (
    df_model["crash_time"]
    .astype(str)
    .str.extract(r'^(\d{1,2})', expand=False)
    .astype(float)
)

# Convert to datetime if not already fixing errors
df_model["date_of_mvc"] = pd.to_datetime(df_model["date_of_mvc"], errors='coerce')

# Extract date features with error handling built-in
df_model["day_of_week"] = df_model["date_of_mvc"].dt.day_name().str[:3]
df_model["month"] = df_model["date_of_mvc"].dt.month
df_model["year"] = df_model["date_of_mvc"].dt.year



df_model["time_of_day"] = pd.cut(
    df_model["hour"],
    bins=[-1, 6, 10, 16, 20, 24],
    labels=["Early Morning", "Morning", "Midday", "Evening", "Night"]
)

df_model["is_weekend"] = df_model["day_of_week"].isin(["Sat", "Sun"])


# Contributing factor grouping

def map_factor(f):
    if f in ["Unspecified", "Other Vehicular"]:
        return "Unspecified/Other Vehicular"
    if f in [
        "Driver Inattention/Distraction", "Driver Inexperience", "Fatigued/Drowsy",
        "Alcohol Involvement", "Lost Consciousness", "Prescription Medication",
        "Reaction to Uninvolved Vehicle"
    ]:
        return "Human Error"
    if f in [
        "Following Too Closely", "Unsafe Lane Changing", "Turning Improperly",
        "Passing or Lane Usage Improper", "Passing Too Closely", "Backing Unsafely",
        "Unsafe Speed", "Traffic Control Disregarded",
        "Failure to Yield Right-of-Way"
    ]:
        return "Driving Errors"
    if f in ["Pavement Slippery", "View Obstructed/Limited"]:
        return "Environmental"
    return "Unknown"

df_model["contributing_factor_group"] = df_model["contributing_factor_vehicle_1"].apply(map_factor)


# Vehicle type grouping

def map_vehicle(v):
    if v in ["Sedan", "4 dr sedan", "PASSENGER VEHICLE"]:
        return "Sedan"
    if v in ["Station Wagon/Sport Utility Vehicle", "SPORT UTILITY / STATION WAGON"]:
        return "SUV"
    if v in ["Pick-up Truck", "PICK-UP TRUCK", "Tractor Truck Diesel", "Box Truck"]:
        return "Truck"
    if v in ["LARGE COM VEH(6 OR MORE TIRES)", "SMALL COM VEH(4 TIRES)"]:
        return "Commercial Vehicle"
    if v in ["Taxi", "TAXI"]:
        return "Taxi"
    if v in ["Bus", "BUS"]:
        return "Bus"
    if v == "VAN":
        return "Van"
    if v == "Bike":
        return "Bicycle"
    if v in ["OTHER", "UNKNOWN", "Unknown"]:
        return "Unknown/Other"
    return "Unknown/Other"

df_model["vehicle_type_grouped"] = df_model["vehicle_type_code1"].apply(map_vehicle)


# Pedestrian/Cyclist features - vuleranable victims

df_model["has_pedestrian"] = np.where(
    df_model["number_of_pedestrians_injured"] + df_model["number_of_pedestrians_killed"] > 0,
    "Yes", "No"
)

df_model["has_cyclist"] = np.where(
    df_model["number_of_cyclist_injured"] + df_model["number_of_cyclist_killed"] > 0,
    "Yes", "No"
)

#convert to categorical
cat_cols = [
    "borough", "is_tunnel", "is_bridge", "is_express_parkway",
    "day_of_week", "month", "year", "time_of_day", "is_weekend",
    "contributing_factor_group", "vehicle_type_grouped",
    "has_pedestrian", "has_cyclist", "injury_occurred"
]

for col in cat_cols:
    df_model[col] = df_model[col].astype("category")

df_model["hour"] = df_model["hour"].astype(float)


# Final modeling dataset

df_model_final = df_model[[
    "injury_occurred", "hour", "day_of_week", "month", "year",
    "time_of_day", "is_weekend", "contributing_factor_group",
    "vehicle_type_grouped", "borough", "is_tunnel", "is_bridge",
    "is_express_parkway", "has_pedestrian", "has_cyclist"
]]


def find_split_year(df, year_col="year", target_train_pct=70):
    # Count collisions by year --- use to make approximate split of 70/30 --- may need to revist as model grows
    collisions_by_year = (
        df.groupby(year_col)
        .size()
        .reset_index(name="yearly_count")
        .sort_values(year_col)
    )
    
    # Calculate cumulative statistics
    collisions_by_year["cumulative_count"] = collisions_by_year["yearly_count"].cumsum()
    collisions_by_year["cumulative_pct"] = (
        collisions_by_year["cumulative_count"] / len(df) * 100
    )
    
    # Find year closest to target percentage
    collisions_by_year["distance_from_target"] = abs(
        collisions_by_year["cumulative_pct"] - target_train_pct
    )
    
    split_year = collisions_by_year.loc[
        collisions_by_year["distance_from_target"].idxmin(), 
        year_col
    ]
    
    actual_pct = collisions_by_year.loc[
        collisions_by_year[year_col] == split_year, 
        "cumulative_pct"
    ].values[0]
    
    print(f"Split year: {split_year}")
    print(f"Actual train percentage: {actual_pct:.2f}%")
    
    return int(split_year)



split_year = find_split_year(df_model_final, year_col="year", target_train_pct=70)

#train test split by year split
df_model_final["year"] = df_model_final["year"].astype(int)

#merge df_model_final with pop_df

# Melt the dataframe to have one row per borough per year
pop_long = pop_df_2020.melt(
    id_vars=["year", "avg_population"],
    value_vars=["bronx", "brooklyn", "manhattan", "queens", "staten_island"],
    var_name="borough",
    value_name="population"
)

#fix borough names
pop_long["borough"] = pop_long["borough"].str.replace("_", " ").str.upper()

#ensure year is int
pop_long["year"] = pop_long["year"].astype(int)

pop_long = pd.DataFrame(pop_long)


#merge the population data
df_model_final = df_model_final.merge(
    pop_long[['borough', 'population']], 
    on=['borough'], 
    how='left'
)

#if row borough is other - set pop to avg
avg_pop_value = pop_long['avg_population'].iloc[0]

df_model_final.loc[df_model_final['borough'] == 'Other', 'population'] = avg_pop_value


df_model_final["train_flag"] = np.where(df_model_final["year"] <= split_year, 1, 0)
df_model_final["year"] = df_model_final["year"].astype("category")

model_train = df_model_final[df_model_final["train_flag"] == 1].copy()
model_test = df_model_final[df_model_final["train_flag"] == 0].copy()

# Fix ordering for time_of_day
order = ["Early Morning", "Morning", "Midday", "Evening", "Night"]
model_train["time_of_day"] = pd.Categorical(model_train["time_of_day"], categories=order, ordered=True)
model_test["time_of_day"] = pd.Categorical(model_test["time_of_day"], categories=order, ordered=True)

model_train = model_train.drop(columns=["train_flag"])
model_test = model_test.drop(columns=["train_flag"])

#print(model_train.head())


#save model train and test
model_train.to_parquet("model_train.parquet", index=False)
model_test.to_parquet("model_test.parquet", index=False)


#upload to s3
s3 = boto3.client("s3")

#create bucke name
bucket_name = "dacss690mvc"
#s3.create_bucket(Bucket = bucket_name)

s3.put_bucket_versioning(
    Bucket=bucket_name,
    VersioningConfiguration={"Status": "Enabled"}
)


#test
#

#Load data into bucket
train_object_key = "train_data/model_train.parquet"
test_object_key = "test_data/model_test.parquet"

s3.upload_file("model_train.parquet", bucket_name, train_object_key)
s3.upload_file("model_test.parquet", bucket_name, test_object_key)


print('upload to bucket complete')

