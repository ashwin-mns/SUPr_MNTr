#what is classification 
#       it is predicting the catagory(span or not spam)
#       output is discrete value not continuous


#logical regression: why not linear regression?
#       linear regression predicts continuous values
#       logical regression predicts discrete values
#       linear regression output : -1,5,2,3,7,8...
# logistic regression output : 0 or 1 (sigmoid function)
#  o(z)=1/1+e^-z
#  it will convert any number into range of 0 to 1
#  if o(z)>0.5 then 1 else 0
#  logistic regression
#z=w1x1+w2x2+b
#then we will apply sigmoid function of z:
#o(z)=1/1+e^-z

#if probability >0.5 ->class 1
#if probability <0.5 ->class 0

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score , confusion_matrix , precision_score , recall_score , f1_score

#load the dataset
data=load_breast_cancer()
x=data.data
y=data.target

print("feature shape",x.shape)
print("target shape",y.shape)

#train test split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

#create yhe model
model=LogisticRegression(max_iter=5000)

#train the model
model.fit(x_train,y_train)

#prediction
y_pred=model.predict(x_test)

#accuracy
accuracy=accuracy_score(y_test,y_pred)
print("accuracy",accuracy)

#confusion matrix
cm=confusion_matrix(y_test,y_pred)
print("confusion matrix:")
print(cm)

#accuracy =(true positive+true negative)/(total predictions)
#precision =(true positive)/(true positive+false positive)
#recall =(true positive)/(true positive+false negative)
#f1 score =(2*precision*recall)/(precision+recall)

precision=precision_score(y_test,y_pred)
print("precision",precision)

recall=recall_score(y_test,y_pred)
print("recall",recall)

f1=f1_score(y_test,y_pred)
print("f1 score",f1)