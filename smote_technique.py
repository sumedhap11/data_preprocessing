# -*- coding: utf-8 -*-
"""
Created on Tue Nov  4 18:24:46 2025

@author: sumed
"""

from sklearn.datasets import  make_classification
from collections import Counter
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

X,y=make_classification(n_classes=2,class_sep=2,
                        weights=[0.95,0.05],
                        n_informative=3,n_redundant=1,
                        n_clusters_per_class=1,
                        n_samples=1000,random_state=42)

print("Original class distribution:",Counter(y))

sns.countplot(x=y)
plt.title("original Class Distribution")
plt.show()

smote=SMOTE(random_state=42)

X_resampled,y_resampled=smote.fit_resample(X,y)
print("Resampled class distribution:",Counter(y_resampled))
      
sns.countplot(x=y_resampled)
plt.title("After SMOTE:Resampled class Distribution")
plt.show()      

########

























