#what is natural language processing (nlp)
#it is a branch of ai that deals with the interaction between computers and humans using natural language
#it is used to understand and process human language
#it is a step by step process that convert raw text to meaningful text
 
# applications of nlp
    #1. machine translation
    #2. sentiment analysis
    #3. text summarization
    #4. chatbots
    #5. speech recognition
    #6. text generation

#eg) "i love this course. it is very useful"
#output: positive

#eg) "i hate this course. it is very boring"
#output: negative

#if we take an unstructured data
#text data and nlp model is trained on it then it will give us the output

#sentence :"apple released a new i phone in 2026"
#nlp tasks
    #entity recognition : apple, iphone, 2025
    #classification : technology news
    #sentiment analysis : positive
    #text summarization
    #machine translation
    #speech recognition
    #text generation

#challenges in nlp
    #1. ambiguity : 2 meaning one word
    #2. synonym : different words same meaning
    #3. noice in text : spelling mistakes, grammar mistakes
    #4. slang : informal language
    #5. dialects : regional differences
    #6. languages : different languages
    #7 misspellings : spelling mistakes
    #8. grammar mistakes : grammar mistakes
    #9. punctuation : punctuation mistakes
    #10. capitalization : capitalization mistakes 
    #11. abbreviations : lol, brb, ttyl
    #12. context understanding : apple released new product
         #apple will be a fruit also a brand 
#eg) "i am feeling blue"
#output: sad

#same word with different meaning

#eg) "the bank is closed"
#output: bank - financial institution

#eg) "the river bank is flooded"
#output: bank - river bank

#process
    #1. collect data
    #2. clean data
    #3. tokenize data
    #4. remove stop words
    #5. stemming
    #6. lemmatization
    #7. vextorisation
    #8. machine learning model
    #9. evaluation
    #10. deployment

#1 in text cleaning we have to remove the punctuaction
#ex) absolutly loved this movie

#2 in tokanization we have to split sentence into words
#output: ["absolutly", "loved", "this", "movie"]

#3 in remove stop words we have to remove the stop words
#ex) absolutly loved this movie
#output: ["absolutly", "loved", "movie"]

#4 in stemming we have to remove the stemming
#ex) absolutly loved this movie
#output: ["absolutly", "love", "movie"]

#5 in lemmatization we have to remove the lemmatization
#ex) absolutly loved this movie
#output: ["absolutly", "love", "movie"]

#6 in vectorization we have to convert the words into vectors
#ex) absolutly loved this movie
#output: ["absolutly", "love", "movie"]

#7 in machine learning model we have to train the model
#ex) absolutly loved this movie
#output: ["absolutly", "love", "movie"]

#8 in evaluation we have to evaluate the model
#ex) absolutly loved this movie
#output: ["absolutly", "love", "movie"]

#9 in deployment we have to deploy the model
#ex) absolutly loved this movie
#output: ["absolutly", "love", "movie"]

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")

text="I absolutly love this movie. It was amazing and inspiring!"

text=text.lower()
print("1. Lowercased:", text)

text=text.translate(str.maketrans("","",string.punctuation))
print("\n2. Punctuation Removed:", text)

tokenizer=word_tokenize(text)
print("\n3. Tokenized:", tokenizer)

stop_words=set(stopwords.words("english"))
# print("\n4. Stop Words:", stop_words) # Commented out because printing 179 words looks messy!

filtered_words=[word for word in tokenizer if word not in stop_words]
print("\n4. Filtered (Stop Words Removed):", filtered_words)

stemmer=PorterStemmer()
stemmed_words=[stemmer.stem(word) for word in filtered_words]
print("\n5. Stemmed (Porter Stemmer):", stemmed_words)

