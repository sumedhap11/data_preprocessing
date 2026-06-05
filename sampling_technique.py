# -*- coding: utf-8 -*-
"""
Created on Tue Nov  4 19:02:01 2025

@author: sumed
"""

import pandas as pd
import numpy as np
data=pd.DataFrame({
    'ID':range(1,101),
    'Age':np.random.randint(20,60,100),
    'Gender':np.random.choice(['Male','Female'],100)})

simple_random_sample=data.sample(frac=0.1,random_state=42)
print("simple Random Sample:\n",simple_random_sample.head())
from sklearn.model_selection import train_test_split
stratified_sample,_=train_test_split(data,
                                     test_size=0.9,
                                     stratify=data['Gender'],
                                     random_state=42)
k=10
systematic_sample=data.iloc[::k]
print("Systematic sample:\n",systematic_sample.head())











