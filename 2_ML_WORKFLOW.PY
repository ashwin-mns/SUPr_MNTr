#ML WORKFLOW

    #1) problem definition
        #predict student marks

    #2) data collection
        #collect data from various sources 

            #GO TO kaggle.com
            #search for "student marks dataset"
            #download the dataset
            #open the dataset
            #look at the data
            #understand the data

import pandas as pd                    #importing pandas (pandas is used to read the dataset)
data=pd.read_csv("Student_Marks.csv")   #reading the dataset
print(data.head())                      #printing the first 5 rows of the dataset

    #3) data preprocessing
        #clean the data

print(data.isnull().sum())               #checking for null values

data.dropna(inplace=True)                #remove null values
print(data.isnull().sum())               #checking for null values

X = data[['time_study']]                  #input features
y = data[['Marks']]                       #output features

from sklearn.model_selection import train_test_split                                      #split the data into training and testing data (20% of data is for testing and 80% is for training)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) #20% of data is for testing and 80% is for training

    #4) model selection
        #select the model

from sklearn.linear_model import LinearRegression #importing linear regression (linear regression is used to predict the output)
model = LinearRegression()                        #creating model (linear regression is used to predict the output)

    #5) model training
        #train the model

model.fit(X_train, y_train) #training model (it defines the best fit line for the given data)

    #6) model evaluation    
        #evaluate the model

from sklearn.metrics import mean_squared_error  #importing mean squared error (mean squared error is used to evaluate the model)
predicted=model.predict(X_test)                 #predicting the output
mse=mean_squared_error(y_test,predicted)        #calculating the mean squared error
print("Mean Squared Error(MSE):", mse)          #printing the mean squared error

    #7) model deployment
        #deploy the model

    #8) model monitoring
        #monitor the model



#ML ALGORITHMS

    #1) linear regression
    #2) logistic regression
    #3) decision tree
    #4) random forest
    #5) support vector machine
    #6) k-nearest neighbors
    #7) k-means clustering
    #8) neural network
    #9) naive bayes
    #10) gradient boosting