#lemmatization and tokenization

#tokenization : it is a process of splitting the text into words called as tokens 
#             (it can be words sentence as well as paragraph)

#tokenization example:

#text : "hello world"
#tokens : ["hello", "world"]

import nltk
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger_eng")

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk import pos_tag
from nltk.corpus import wordnet

text = "hala madrid is a very good team"
tokens = word_tokenize(text)
print(tokens)

#problem  :it reduces many unimportant words
#solution : use stopwords

#stop words are very common words which wont carry any meaning
#eg) i, a, the, is, are, was, were, etc
#it creates noise in the data
#benefits of removing stop words:
    #1. reduces the size of the data
    #2. reduces the processing time
    #3. improves the accuracy of the model
    #4. reduces the memory usage

txt="the barcelona is a weak team"
tokenz=word_tokenize(txt)
print(tokenz)

stop_words=set(stopwords.words("english"))
filtered_tokens=[]
for word in tokenz:
    if word.lower() not in stop_words:
        filtered_tokens.append(word)

print(filtered_tokens)


#lemmatization : it is a process of converting words into their base form


 #lemmatization example:

#words : running, ran, runs
#base form : run   

from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

text="the barcelona is the weakest team among the craziest teams"
tokenzz=word_tokenize(text)
print(tokenzz)

# Helper function to map NLTK POS tags to WordNet POS tags
def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

# Perform POS tagging
pos_tags = pos_tag(tokenzz)
print("\n[Debug] POS Tags:", pos_tags)

lemmas = []
for word, tag in pos_tags:
    wntag = get_wordnet_pos(tag)
    lemma = lemmatizer.lemmatize(word, pos=wntag)
    lemmas.append(lemma)
    # print(f"[Debug] {word} ({tag}/{wntag}) -> {lemma}")

print("\nFinal Lemmatized Output:")
print(lemmas)
