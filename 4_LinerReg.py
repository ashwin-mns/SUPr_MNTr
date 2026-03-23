#linear_regression
    #it is used for regression problems and it will predict continous values
    #it finds the best fit straight line, which means it will minimize the error
    #y=mx+c is equation of straight line
    #where:
        #x=input feature (independent)
        #y=predicted value
        #m=slope
        #c=intercept

#in ml terms
    #y=b0+b1x is equation of best fit straight line 

    #mse=1/nsummation(y-y)^2 is thr equation of mean squared error

#the algorithm tries different slopes and intercepts to reduce error and finds the best fit straight line

#predict salary based on experience 

import numpy as np #    import numpy
import pandas as pd #import pandas
import matplotlib.pyplot as plt #import matplotlib
from sklearn.linear_model import LinearRegression #import linear regression
from sklearn.model_selection import train_test_split #import train test split
from sklearn.metrics import mean_squared_error #import mean squared error

#data
exp=np.array([1,2,3,4,5,6,7,8,9,10]).reshape(-1, 1) #features
salary=np.array([30000,40000,50000,60000,70000,80000,90000,100000,110000,120000]) #target

#split the data into training and testing sets
x_train,x_test,y_train,y_test=train_test_split(exp,salary,test_size=0.2,random_state=42) #split the data into training and testing sets

#create a linear regression model
model=LinearRegression() #create a linear regression model

#train the model
model.fit(x_train,y_train) #train the model

#prediction
y_pred=model.predict(x_test) #predict the values

#evaluation
print("slope",model.coef_) #print the slope
print("intercept",model.intercept_) #print the intercept
print("mean squared error",mean_squared_error(y_test,y_pred)) #print the mean squared error
print("R2 score",model.score(x_test,y_test)) #print the R2 score

#visualisation
plt.scatter(exp,salary,color="red") #plot the actual values
plt.plot(exp,model.predict(exp),color="blue") #plot the predicted values
plt.xlabel("experience") #x-axis label
plt.ylabel("salary") #y-axis label
plt.title("experience vs salary") #plot title
plt.show() #show the plot

#assumptions of linear regression 
    #linearity
    #homoscedasticity
    #normality
    #independence of errors
    #no multicollinearity

#price=b0+b1(area)+b2(bedrooms)