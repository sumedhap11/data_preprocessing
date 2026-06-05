# -*- coding: utf-8 -*-
"""
Created on Mon Nov  3 18:16:49 2025

@author: sumed
"""

#Q1
import pandas as pd
df=pd.read_csv("c:/6-data_preprocessing/synthetic_sales_dataset.csv")

print(df.head())
print(df.info())

mean_holidays_ignore_na=df['Holidays'].mean(skipna=True)
print("Average Holidays:",mean_holidays_ignore_na)

median_holidays=df['Holidays'].median()
df['Holidays_filled']=df['Holidays'].fillna(median_holidays)

mean_holidays_after_fill=df['Holidays_filled'].mean()

print("Median of Holidays:",median_holidays)
print("Average Holidays:",mean_holidays_after_fill)

mean_sales_raw=df['sales'].mean()
std_sales_raw=df['Sales'].std()
print("Mean Sales(raw):",mean_sales_raw)
print("Standard Deviation (raw):",std_sales_raw)

Q1 = df['Sales'].quantile(0.25)
Q3 = df['Sales'].quantile(0.75)
IQR = Q3 - Q1

# Define boundaries
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Filter outliers
df_no_outliers = df[(df['Sales'] >= lower_bound) & (df['Sales'] <= upper_bound)]

mean_sales_no_outliers = df_no_outliers['Sales'].mean()

print("Mean Sales after removing outliers:", mean_sales_no_outliers)
print("Change in Mean:", mean_sales_no_outliers - mean_sales_raw)

#Q2


















