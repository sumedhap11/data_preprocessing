# -*- coding: utf-8 -*-
"""
Created on Tue Nov  4 19:13:40 2025

@author: sumed
"""
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import standaedScaler,MinMaxScaler,PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceTreshold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

df=sns.load_dataset('titanic')
print("Initial Shape:",df.shape)
df.head()

print("Missing value:\n",df.isnull().sum())
df.drop(columns=['deck'],inplace=True)

cat_cols=df.select_dtypes(include='object').columns
num_cols=df.select_dtypes(include=['int64','float64']).columns

for col in cat_cols:
    df[col].fillna(df[col].mode()[0],inplace=True)
    
for col in num_cols:
    df[col].fillna(df[col].mean(),inplace=True)

print("Missing value:\n",df.isnull().sum())  
df.drop_duplicates(inplace=True)
print("after removing duplicates:",df.shape)
  
#####
#outlier
sns.boxplot(df.age)
sns.boxplot(df.fare)
from feature_engine.outliers import Winsorizer

winsor=Winsorizer(
    capping_method='iqr',
    tail='both',
    fold=1.5,
    variables=['age'])

df_t=winsor.fit_transform(df[['age']])
sns.boxplot(df['age'])
sns.boxplot(df_t['age'])

winsor=Winsorizer(
    capping_method='iqr',
    tail='both',
    fold=1.5,
    variables=['fare'])

df_t=winsor.fit_transform(df[['fare']])
sns.boxplot(df['fare'])
sns.boxplot(df_t['fare'])
######
df_scaled=df.copy()

scaler_std= StandardScaler()
df_scaled[num_cols]=scaler_std.fit_transform(df_scaled[num_cols])

scaler_minmax=MinMaxScaler()
df_minmax=df.copy()
df_minmax[num_cols]=scaler_minmax.fit_transform(df_minmax[num_cols])

######
sns.histplot(df.fare,kde=True)
df['fare_log']=np.log1p(df['fare'])
sns.histplot(df.fare_log,kde=True)

from sklearn.preprocessing import PowerTransformer

pt=PowerTransformer(method='box-cox')
fare_positive=df['fare']>0
df.loc[fare_positive,'fare_boxcox']=pt.fit_transform(df.loc[fare_positive,['fare']])
sns.histplot(df['fare'],kde=True).set_title("original fare")
sns.histplot(df['fare_boxcox'].dropna(),kde=True).set_title("Box-Cox Transformed Fare")

#########
df['consonant']=1
from sklearn.feature_selection import VarianceThreshold
selector=VarianceThreshold(threshold=0.0)
df_var=selector.fit_transform(df.select_dtypes(include=['float64','int64']))
##########
df_dummies=pd.get_dummies(df,drop_first=True)
print("Shape after dummies:",df_dummies.shape)

########
#smote
#spli features and target
X=df_dummies.drop(columns='survived')
y=df_dummies['survived']

smote=SMOTE(random_state=42)
X_res,y_res= smote.fit_resample(X,y)

from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE

imputer=SimpleImputer(strategy='mean')

X_imputed=imputer.fit_transform(X)

smote=SMOTE(random_state=42)
X_resampled,y_resampled=smote.fit_resample(X_imputed,y)
print("Before SMOTE:",y.value_counts())
print("After SMOTE:",pd.Series(y_resampled))


























