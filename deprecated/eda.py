import pandas as pd
import numpy as np

train = pd.read_csv('train-test.csv')
print("Train columns:", train.columns.tolist())
print(train.head(2))

val = pd.read_csv('validation.csv')
print("Val columns:", val.columns.tolist())

dec = pd.read_csv('december-chart-inputs.csv')
print("Dec columns:", dec.columns.tolist())

# Check missing values
print("\nTrain missing:")
print(train.isnull().sum())

print("\nVal missing:")
print(val.isnull().sum())
