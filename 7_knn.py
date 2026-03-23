#knn algorithm
#what is knn?
#           knn is a superwised machine learning algorithm
#           it is used for both classification and regression problems
#           it is a lazy leaners which means no trining phase
#           it stores all the training data and predicts the output based on the nearest neighbors
#           how it works?
#           1.calculate the distance between the new data point and all the training data points
#           2.find the k nearest neighbors
#           3.predict the output based on the majority vote
#           non parametric algorithm(no assumption about data distribution)
#           
#           "imagine u move to a new appartment and u want to know the area is good por bad ?
#           u ask 5 of ur friends who live nearby and 4 of them say its good and 1 says its bad
#           then u will predict that the area is good"
#this is knn algorithm

#distance matrix
#euclidean distance
#           it is used to calculate the distance between the new data point and all the training data points
#d = root(xi-yi)^2
#           d=sqrt((x2-x1)^2+(y2-y1)^2)
#a = {2,3}
#b = {5,7}

#d = sqrt((5-2)^2+(7-3)^2)
#d = sqrt((3)^2+(4)^2)
#d = sqrt(9+16)
#d = sqrt(25)
#d = 5

#manhattan distance
#           it is used to calculate the distance between the new data point and all the training data points
#d = |x1-x2|+|y1-y2|
#a = {2,3}
#b = {5,7}

#d = |2-5|+|3-7|
#d = |-3|+|-4|
#d = 3+4
#d = 7

#minkowski distance
#           it is used to calculate the distance between the new data point and all the training data points
#d = (|x1-x2|^p+|y1-y2|^p)^(1/p)
#a = {2,3}
#b = {5,7}
#p = 3

#d = (|2-5|^3+|3-7|^3)^(1/3)
#d = (|-3|^3+|-4|^3)^(1/3)
#d = (27+64)^(1/3)
#d = (91)^(1/3)
#d = 4.4979

#hamming distance
#           it is used for categorical, boolean, or string data to count mismatching positions
#           it calculates the number of positions at which the corresponding symbols are different
#a = "1011101"
#b = "1001001"
#
#hamming distance = 2 (because they differ in the 3rd and 5th positions)

#feature scaling:
#it is used to scale the data to a certain range
#distance based algorithm = scaling is mandatory

#working of knn
#1.calculate the distance between the new data point and all the training data points
#sort the distances
#2.find the k nearest neighbors(classification)
#3.predict the output based on the majority vote(classification)
#4.predict the output based on the average of the k nearest neighbors(regression)

import numpy as np
from collections import Counter
X_train=np.array([[150,50],
                [160,60],
                [170,70],
                [180,80],
                [190,90]])
y_train=np.array(["fit","fit","unfit","unfit","unfit"])

#euclidean distance

def ed(a,b):
    return np.sqrt(np.sum((a-b)**2))
def knn(X_train,y_train,test_point,k=3):
    distances=[]
    for i in range(len(X_train)):
        dist=ed(test_point,X_train[i])
        distances.append((dist,y_train[i]))
    distances.sort(key=lambda x:x[0])
    neighbors=distances[:k]
    labels= [label for _,label in neighbors]
    most_common=Counter(labels).most_common(1)
    return most_common[0][0]
test_point=np.array([165,65])
prediction=knn(X_train,y_train,test_point, k=3)
print("prediction",prediction)