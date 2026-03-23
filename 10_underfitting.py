#underfitting 
#model is too simple to capture the pattern in the data
#it performs poorly on both training and testing data
#solution: use a more complex model or increase the training data

#ex) depth = 1
#result:low train accuracy, low test accuracy
#graph:straight line trying to fit curved data
#eg)student learn only impoertant points

#overfitting 
#model is too complex and it has memorized the training data
#it performs well on the training data but performs poorly on the test data
#solution: use a simpler model or decrease the training data

#eg) max_depth = none
#result : 100% train accuracy poor test accuracy
#why : it memorize training data
#eg)student memorize entire book

#perfectfit
#model is neither too simple nor too complex
#it performs well on both training and testing data
#solution: use a model with appropriate complexity

#eg)student understand the concept and can answer any question

#random forest
     #problem : high in varience and overfitting
     #solution : building many trees

#it uses: bootstrap sampling and random feature selection
          #majority voting

#working
     #1.create 100 random samples from training data
     #2.build 100 decision trees on these samples
     #3.each tree predicts the output
     #4.majority vote decides the final output

#200 mails train, in that 100 mails test & 100 mails check

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

#load the dataset
iris = load_iris()
x = iris.data
y = iris.target

#train test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

#create model
rf_model=RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

#train the model
rf_model.fit(x_train,y_train)

#make prediction
y_pred=rf_model.predict(x_test)

#accuracy
print("random forest accuracy:",accuracy_score(y_test,y_pred))
