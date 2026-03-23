#decision treem &random forest over-fitting and under-fitting
#over-fitting
#       when the model is trained on the training data and it performs well on the training data but performs poorly on the test data
#       it means the model is too complex and it has memorized the training data
#under-fitting
#       when the model is trained on the training data and it performs poorly on the training data and also performs poorly on the test data
#       it means the model is too simple and it has not learned the training data

#a decision tree is a supervised learning algorithm
#it split data into branches based on the feature conditions

#how it works
    #choose best feature to split the data
    #using gini index or entropy
    #split the dataset into branches based on the feature conditions
    #repeat the process until the data is split into branches
    #predict the output based on the majority vote

#entropy measures the impurity in the data sets
#entropy = -p1logp1-p2logp2
#where p1 and p2 are the probabilities of the two classes

#gini index measures the impurity in the data sets
#gini index = 1-p1^2-p2^2
#where p1 and p2 are the probabilities of the two classes

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn import tree
from sklearn.datasets import load_iris
#load the dataset
iris=load_iris()
x=iris.data
y=iris.target
#train test split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42)

model=DecisionTreeClassifier(criterion='gini',max_depth=3)

model.fit(x_train,y_train)

y_pred=model.predict(x_test)
print("accuracy",accuracy_score(y_test,y_pred))
plt.figure(figsize=(12,8))
tree.plot_tree(model,feature_names=iris.feature_names,class_names=iris.target_names,filled=True)
plt.show()

