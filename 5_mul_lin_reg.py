#let us predict the house [redicting using area, bedrooms

import numpy as np #import numpy
import pandas as pd #import pandas
import matplotlib.pyplot as plt #import matplotlib
from sklearn.linear_model import LinearRegression #import linear regression


data={
    "area":[1000,1200,1500,1800,2000], #features
    "bedrooms":[2,3,3,4,4], #features
    "price":[500000,600000,700000,800000,900000] #target
}
df=pd.DataFrame(data) #create a dataframe
x=df[["area","bedrooms"]] #features
y=df["price"] #target

#MODEL
model=LinearRegression() #create a linear regression model
model.fit(x,y) #train the model

#PREDICTION
new_house=pd.DataFrame([[2200,3]], columns=["area","bedrooms"]) #create a new house
predicted_price=model.predict(new_house) #predict the price
print("predicted price",predicted_price) #print the predicted price
