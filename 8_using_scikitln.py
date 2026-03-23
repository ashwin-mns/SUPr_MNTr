import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris

#load the dataset
data=load_iris()
x=data.data
y=data.target

#train test split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

#feature scaling
scalar=StandardScaler()
x_train=scalar.fit_transform(x_train)
x_test=scalar.transform(x_test)

#model
model=KNeighborsClassifier(n_neighbors=5, metric='euclidean')

#train the model
model.fit(x_train,y_train)

#make prediction
y_pred=model.predict(x_test)

#evaluate
accuracy=accuracy_score(y_test,y_pred)
print("accuracy",accuracy)

