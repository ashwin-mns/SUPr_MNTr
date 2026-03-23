#bag og words , TF IDF AND TEXT VECTORISATION

#why a machine needs numbers
    #machine understand the numbers not sentences
    #so we have to convert the text into numbers
    #this process is called as text vectorisation

#problem : it does not consider the order of the words
    #solution :     bag of words
    #         :     use TF IDF

#bag of words
    #it is a method of text vectorisation
    #how many times a words appears in the text

#step 1:build vocabulary
    #vocabulary is the set of all unique words in the text

#step 2:create a vector for each word
    #vector is a list of numbers that represents the word
    #eg) hello -> 1, world -> 2

#step 3:create a vector for each document
    #vector is a list of numbers that represents the document
    #eg) hello world hello -> [2, 1]
    #eg) hello world world -> [1, 2]

#eg)
    #text = "world hello world"
    #tokens = ["world", "hello", "world"]
    #vector = [2, 1]

#it will ingores grammerws and wrong words
 
 #eg) i love nlp
 #vector = [1, 1, 1]

 #eg) nlp love i
 #vector = [1, 1, 1]
 
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

documents=[
    "i love nlp",
    "i love machine learning",
    "nlp is fun"
]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(documents)

print("vocabulary : \n")
print(vectorizer.get_feature_names_out())
print("\ntfidf matrix : \n",X.toarray())

#row = document
#column = word
#value = count of word in document
    
    #PROBLEM WITH BAG OF WORDS : COMMON WORDS ARE GIVEN MORE IMPORTANCE
    #SOLUTION : TF IDF

    #EG)
    #text1 = "i love nlp"
    #text2 = "i love machine learning"
    #text3 = "nlp is fun"

    #vector1 = [1, 1, 1, 0, 0, 0]
    #vector2 = [0, 1, 0, 1, 1, 0]
    #vector3 = [0, 0, 0, 0, 0, 1]

    #eg) movie was good
    #eg) movie was bad
    #eg) movie was very good    
    #eg) movie was very bad

    #vector1 = [1, 1, 1]
    #vector2 = [1, 1, 1]
    #vector3 = [1, 1, 1, 1]
    #vector4 = [1, 1, 1, 1]

    #but it gives no useful meaning so we reduce importance of frequent words, we reduce importance of common words
    #so we use TF IDF

    #TF = term frequency
        #EG) AI AI ML (2 1)
        #TF = 2/3 1/3

    #IDF = inverse document frequency
        #measures words rarity across documents

        #formula : log(total number of documents / number of documents with word)

        #EG) doc1: AI is future
        #eg) doc2: AI is powerful
        #eg) doc3: AI is revolutionary
    
    #ai word repeated in the all the documents
    #so we reduce importance of ai word
    #so we increase importance of rare words

#IDF is low score, but word "future" appears only once -> high score

