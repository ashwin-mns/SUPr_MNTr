#sentiment analysis
    #it is the process of identifying emotion and opinion in text

    #eg)
        #text = "i love nlp"
        #sentiment = "positive"

        #text = "i hate nlp"
        #sentiment = "negative"

        #text = "i like nlp"
        #sentiment = "positive"

        #text = "i dont like nlp"
        #sentiment = "negative"

        #how it works
        #text-preprocessing-vectorisation-model-prediction

        #1) input text-- "I Love This Movie MORE    THAN 3 TIMES!!!"


        #2) text preprocessing

            #remove punctuation- [!@#$%^&*()_+=-`~[]\{}|;':",./<>?]
                #EG) "i love this movie more than 3 times!!!" -> "i love this movie more than 3 times"

            #remove extra spaces- [ ]
                #EG) "i love this movie more than 3 times"    -> "i love this movie more than 3 times"
            
            #lower case- [A-Z]
                #EG) "i love this movie more than 3 times"    -> "i love this movie more than 3 times"
            
            #remove stop words- [is,the,a,an,in,on,at,to,for,with,by,from,of,and,or,but,not,no,yes,i,you,he,she,it,we,they,me,him,her,us,them]
                #EG) "i love this movie more than 3 times"    -> "i love this movie more than 3 times"
            
            #stemming or lemmatization- [ing,ed,s,es]
                #EG) "i love this movie more than 3 times"    -> "i love this movie more than 3 times"

           
        
        #3) vectorisation
            #bag of words
            #TF IDF
            
        
        #4) model
            #naive bayes
            #logistic regression
            #support vector machine
            #decision tree
            #random forest
            #gradient boosting
            #neural network
           
        
        #5) prediction
        #positive or negative

#what is text classification
    #it is the process of assigning a category or class to a text

    #eg)
        #text = "i love nlp"
        #category = "positive"

        #text = "i hate nlp"
        #category = "negative"

        #text = "i like nlp"
        #category = "positive"

        #text = "i dont like nlp"
        #category = "negative"
            
#common algorithms
    #naive bayes            :based on probability
    #logistic regression    :based on probability
    #support vector machine :based on geometry
    #decision tree          :based on rules
    #random forest          :based on rules
    #gradient boosting      :based on rules
    #neural network         :based on deep learning

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#create database
data={
    "text": ["i love nlp", "i hate nlp", "i like nlp", "i dont like nlp", "nlp is great", "nlp is bad", "i enjoy nlp", "i dislike nlp", "it is amazing", "it is terrible"],
    "sentiment": ["positive", "negative", "positive", "negative", "positive", "negative", "positive", "negative", "positive", "negative"]
}
df=pd.DataFrame(data)

#split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["sentiment"], test_size=0.2, random_state=42)

#vectorize the text
vectorizer = CountVectorizer()
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

#train the model
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

#predict the sentiment  
y_pred = model.predict(X_test_vectorized)

#evaluate the model
#accuracy
print("Accuracy : ", accuracy_score(y_test, y_pred))
#classification report
print("Classification Report : ", classification_report(y_test, y_pred))
#confusion matrix
print("Confusion Matrix : ", confusion_matrix(y_test, y_pred))

#test with custom data
sample=["i love nlp","i hate nlp","i like nlp","i dont like nlp"]
sample_vectorized = vectorizer.transform(sample)
sample_prediction = model.predict(sample_vectorized)
print(sample_prediction[0])

