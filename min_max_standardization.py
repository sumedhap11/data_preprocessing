# -*- coding: utf-8 -*-
"""
Created on Fri Oct 31 19:18:42 2025

@author: sumed
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScalar,StandardScaler

data=pd.DataFrame({
    'income':[25000,48000,55000,72000,100000],
    'age':[21,25,30,35,40]})

print("Original data :\n",data)

min_max_scaler= MinMaxScalar()
normalized_data=min_max_scaler.fit_transform(data)
normalized_df=pd.DataFrame(normalized_data,columns=data.columns)
print("\nNormalized Data (0-1 range:\n",normalized_df)

standard_scaler=StandardScaler()
standardized_data=standard_scaler.fit_transform(data)
standardized_df=pd.DataFrame(standardized_data,columns=data.columns)
print("\nStandardized  Data(mean=0,std=1:\n",standardized_df)

################


















