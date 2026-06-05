# -*- coding: utf-8 -*-
"""
Created on Mon Nov  3 05:09:56 2025

@author: user
"""

# Q1: Data Understanding & Common Mistakes
# ----------------------------------------
# Dataset: synthetic_sales_dataset.csv
# Columns: Month, Sales, Discount%, Holidays

import pandas as pd
import numpy as np

# Read the dataset
df = pd.read_csv("synthetic_sales_dataset.csv")

# ----- Mistake 1: Ignoring Missing Values -----
print("=== Mistake 1: Missing Values in 'Holidays' ===")

# Average Holidays ignoring missing values (correct)
avg_holidays_ignore_na = df["Holidays"].mean(skipna=True)
print(f"Average Holidays (ignoring missing): {avg_holidays_ignore_na:.2f}")

# Fill missing Holidays with median
median_holidays = df["Holidays"].median(skipna=True)
df["Holidays_filled"] = df["Holidays"].fillna(median_holidays)

# Average Holidays after filling
avg_holidays_after_fill = df["Holidays_filled"].mean()
print(f"Median used for fill: {median_holidays}")
print(f"Average Holidays (after fill): {avg_holidays_after_fill:.2f}")

# ----- Mistake 2: Ignoring Outliers -----
print("\n=== Mistake 2: Outliers in 'Sales' ===")

# Mean and std before treating outliers
mean_before = df["Sales"].mean()
std_before = df["Sales"].std()
print(f"Sales Mean (before): {mean_before:.2f}")
print(f"Sales Std  (before): {std_before:.2f}")

# Detect outliers using IQR method
Q1 = df["Sales"].quantile(0.25)
Q3 = df["Sales"].quantile(0.75)
IQR = Q3 - Q1
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

# Remove outliers
df_no_outliers = df[(df["Sales"] >= lower_limit) & (df["Sales"] <= upper_limit)]

# Mean and std after removing outliers
mean_after = df_no_outliers["Sales"].mean()
std_after = df_no_outliers["Sales"].std()

print(f"\nSales Mean (after removing outliers): {mean_after:.2f}")
print(f"Sales Std  (after removing outliers): {std_after:.2f}")

# Show how much mean changed
mean_change = mean_before - mean_after
print(f"\nChange in mean after removing outliers: {mean_change:.2f}")
################################################

Q-5 
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Generate synthetic data
np.random.seed(42)
right_skewed = np.random.exponential(scale=2.0, size=1000)
left_skewed = np.max(right_skewed) + 1 - right_skewed

# --- Transformations ---
# Log transform for right-skewed
right_log = np.log(right_skewed)

# Reflect + Box-Cox for left-skewed
y_reflect = np.max(left_skewed) + 1 - left_skewed
left_boxcox, lambda_used = stats.boxcox(y_reflect)

# --- Print summary ---
print(f"Right skewness (original): {stats.skew(right_skewed):.4f}")
print(f"Right skewness (log):      {stats.skew(right_log):.4f}")
print(f"Left skewness (original):  {stats.skew(left_skewed):.4f}")
print(f"Left skewness (Box-Cox):   {stats.skew(left_boxcox):.4f} (λ={lambda_used:.4f})")

# --- Plot ---
plt.figure(figsize=(10,8))

plt.subplot(2,2,1)
plt.hist(right_skewed, bins=40)
plt.title("Right-skewed (original)")

plt.subplot(2,2,2)
plt.hist(right_log, bins=40)
plt.title("Right-skewed (log-transformed)")

plt.subplot(2,2,3)
plt.hist(left_skewed, bins=40)
plt.title("Left-skewed (original)")

plt.subplot(2,2,4)
plt.hist(left_boxcox, bins=40)
plt.title("Left-skewed (reflected + Box-Cox)")

plt.tight_layout()
plt.show()
####################################