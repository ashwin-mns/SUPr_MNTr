# 1. what is features?

    #features are the input variables that are used to predict the output
    #features are used to train the model (input)
    #eg) time_study is a feature 

# 2. what is label?

    #the label is the output variable which is predicted by the model
    #label is used to test/evaluate the model (output)
    #eg) marks is the label

    #example:
    #features : time_study
    #label    : marks
    
import pandas as pd            #importing pandas (pandas is used for data manipulation)
data={"hours":[1,2,3,4,5],     #input data
      "marks":[35,40,45,50,60] #output data
      }
df=pd.DataFrame(data)          #creating dataframe

X=df["hours"]                  #features
y=df["marks"]                  #label

print("features:/n",X)         #x= what model uses to predict
print("label:/n",y)            #y= what model tries to predict



# 3. diabetics prediction : age, glucose, pressure, insulin, diabetes

    #in this which are features and labels ?

    #features : age, glucose, pressure, insulin
    #label    : diabetes



# 4. train_test_split (problem statement)

#if we train and test same data :the model will not learn
#so we use train_test_split     : to avoid overfitting and underfitting


#so training the data is studying and testing data is writing in the exam
#if exam questions are not in studying questions :the model will not perform well


#if same exam-questions are practiced in studying, fake confidence will be there.
#if exam questins are unseen, then true confidence and true evaluation will be there.


#overfitting   : the data used will be too much to train the model
#underfitting  : the data used will not be enough to train the model
#good fit      : the data used will be enough to train the model



# 5. what is train test split? (solution)

    #we divide the data into two parts
    #one part is for training and the other part is for testing
    #eg) 80% of data is for training and 20% of data is for testing


    #why we need train test split?

        #if we train and test same data : the model will not learn
        #so we use train_test_split

        #so training data is studying and testing data is exam



#x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) #spliting the data. 
                                                                                          #each defines that how much data is for training and testing

#test size    = 0.2    =>   20% of data is for testing
#random state = 42     =>   what is 42?               => it is a seed value. 
#                           what is seed value?       => it is a random value. 
#                           what is random value?     => it is a value that is generated randomly.


#if random state/random split is not given/not done :the model will not learn
#if random state/random split is given/done         :the model will learn


#fit is learning phase
#predict is testing phase


# 6. model evaluation (how do we know the model is good?)

    #1. regression metrics:

        #mean absolute error : it defines the average difference between the predicted and actual values
        #                      equation = (actual - predicted) /n

        #mean squared error : it defines the average squared difference between the predicted and actual values
        #                      equation = (actual - predicted)^2 /n
        
        #R2 score : it defines the coefficient of determination. it tells how well model explains the data
        #                      equation = 1 - (sum of squared residuals / sum of squares total)


    #2. classification metrics:

        #accuracy : (correct predictions / total predictions)

        #precision : (true positives / (true positives + false positives))

        #recall : (true positives / (true positives + false negatives))

        #f1 score : (2 * precision * recall) / (precision + recall)

        #confusion matrix : it is a table that shows the performance of a classification model
                            #which is true positive,true negative,false positive,false negative


    #if training accuracy =80% and testing accuracy is 60% then this is called overfitting (memorized)
    #if training accuracy =60% and testing accuracy is 60% then this is called underfitting (not learned) 
    #if training accuracy =80% and testing accuracy is 80% then this is called good fit (learned and generalized)