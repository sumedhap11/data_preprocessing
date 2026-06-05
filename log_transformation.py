# -*- coding: utf-8 -*-
"""
Created on Fri Oct 31 18:57:12 2025

@author: sumed
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
#Generate right skewed data
np.random.seed(0)
data=np.random.exponential(scale=2,size=1000)
sns.histplot(data)
#apply log transformation
log_data=np.log(data+1)
#plot both distributions
fig,axes=plt.subplots(1,2,figsize=(12,5))

sns.histplot(data,kde=True,ax=axes[0],color="tomato")
axes[0].set_title("Original Right-Skewed data")

sns.histplot(log_data,kde=True,ax=axes[1],color="seagreen")
axes[1].set_title("After log Transformation")
plt.tight_layout()
plt.show()

print("Skewness before log:",pd.Series(data).skew())
print("skewness after log:",pd.Series(log_data).skew())

#################3







