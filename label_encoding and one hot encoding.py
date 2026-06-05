# -*- coding: utf-8 -*-
"""
Created on Fri Oct 31 19:43:10 2025

@author: sumed
"""

import pandas as pd
from sklearn.preprocessing import OneHotEncoder
enc=OneHotEncoder()
#we use ethnic diversity dataset
df=pd.read_csv("c:/6-data_preprocessing/ethnic diversity.csv")
df.dtypes

df=df[['Salaries','age','Position','state','Sex','MaritalDesc','CitizenDesc','EmploymentStatus','Department','Race']]
enc_df=pd.DataFrame(enc.fit_transform(df.iloc[:,2:]).toarray())

############
from sklearn.preprocessing import LabelEncoder
labelencoder=LabelEncoder()
X=df.iloc[:,0:9]
y=df['Race']
df.columns

X['Sex']=labelencoder.fit_transform(X['Sex'])
X['MaritalDesc']=labelencoder.fit_transform(X['MaritalDesc'])
X['CitizenDesc']=labelencoder.fit_transform(X['CitizenDesc'])

y=labelencoder.fit_transform(y)
y=pd.DataFrame(y)
df_new














