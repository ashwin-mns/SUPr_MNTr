import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report

#create datasets
data={
    "CGPA":[8.5,8.2,7.9,7.6,7.3,7.0,6.7,6.4,6.1,5.8],
    "aptitude":[85,82,79,76,73,70,67,64,61,58],
    "projects" :[1,1,1,1,1,0,0,0,0,0],
    "internship":[1,1,1,1,1,0,0,0,0,0],
    "communication":[85,82,79,76,73,70,67,64,61,58],
    "placed":[1,1,1,1,1,0,0,0,0,0]
}
df=pd.DataFrame(data)
print(df)

x=df.drop("placed",axis=1) #input features
y=df["placed"] #output variable

#input feature->model->prediction

#train test split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

#create a logistical regression model
model=LogisticRegression()

#train the model
model.fit(x_train,y_train)

#prediction
prediction=model.predict(x_test)
print("predicted values",prediction)

#evaluation
accuracy=accuracy_score(y_test,prediction)
print("accuracy score",accuracy)
print("classification report",classification_report(y_test,prediction))

new_student=[[8.5,85,1,1,85]]
prediction=model.predict(new_student)
if prediction[0]==1:
    print("student is placed")
else:
    print("student is not placed")

importance=pd.DataFrame({
    "feature":x.columns,
    "importance":model.coef_[0]
})
print(importance)
#when pewswnting the model explain5 things
#problem statement
#dataset
#model
#evaluation
#prediction

#why we need to make datas for training and testing
#   to cheak whether the model actually learns the pattern or not
