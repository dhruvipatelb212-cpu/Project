# -*- coding: utf-8 -*-
"""
Created on Sun Feb  6 09:58:28 2022

@author: Admin'
"""

import pandas as pd
import numpy as np
from statistics import mean
from matplotlib import style
dataset = pd.read_csv("petrol_consumption.csv")

#print(dataset.head(20))

x = dataset.iloc[:].values
y = dataset.iloc[:].values


#print(x)
#print(y)

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test= train_test_split(x,y,random_state=1)

print(x_train.shape)
print(y_train.shape)

print(x_test.shape)
print(y_test.shape)

from sklearn.linear_model import LinearRegression
ml = LinearRegression()
ml.fit(x_train,y_train)

print(ml.intercept_)

print(ml.coef_)


