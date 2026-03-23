#why random forest why not decision tree?
    #bcs decision tree overfit as well as high varience and deploy multiple tree
#unsuperviswd learning
    #train using unlabeled datas
    #unlabelled data = no output variable
    #unsupervised learning = no output variable
    #unsupervised learning = no output variable

#imagine u entered customers with thousands of customers
#the company doesnot know who likes eletronics, whoi buys grocerries, who buys fashion
#we group the similar customers automatically
#we can discover the pattern
#this pattern is called unsupervised learning

#the type of machine learning where no labeled output is given in an algorithm finds the hidden patterns

#types
#1. clustering               group similar data points
#                           eg)customer segmentation
#                           eg)image segmentation
#                           eg)recommendation systems
#2. dimensionality reduction
#3. association rule mining  find relationship
#                           eg)market basket analysis

#k mean clustering
#group of data into k clusters


#where k = number of groups
#
#cluster data:

#eg

#age=25,30,35,40,45,50,55,60,65,70
#income=50000,60000,70000,80000,90000,100000,110000,120000,130000,140000

#k=3
#cluster1=25,30,35,40,45,50(young)
#cluster2=55,60,65,70(middle)
#cluster3=50000,60000,70000,80000,90000,100000,110000,120000,130000,140000(high)

#how k mwan alg works
#1.choose k value
#2.initialize random centroids(alg randomly select 2 center points)
#3.assign each data point to the nearest centroid(distance between data point and centroid)
#   we use euclidean distance
#4.recalculate the centroid(mean of each cluster)(update by avg of all points in cluster)
#5.repeat step 3 and 4 until the centroids do not change(stable : centroid stop changing)

#eg)
#point(2,3)
#centroid1(1,2)
#centroid2(4,5)

#distance between point and centroid1
#d = sqrt((2-1)^2+(3-2)^2)
#d = sqrt((1)^2+(1)^2)
#d = sqrt(1+1)
#d = sqrt(2)
#d = 1.414

#distance between point and centroid2
#d = sqrt((2-4)^2+(3-5)^2)
#d = sqrt((-2)^2+(-2)^2)
#d = sqrt(4+4)
#d = sqrt(8)
#d = 2.828

#point(2,3) is assigned to centroid1

#eg 2 )
#clusterpoints = (2,3),(4,5),(6,7)
#centroid1 = (2+4+6)/3,(3+5+7)/3
#centroid1 = (12)/3,(15)/3
#centroid1 = (4,5)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

#dataset
data = {
    "age":[25,30,35,40,45,50,55,60,65,70],
    "income":[50000,60000,70000,80000,90000,100000,110000,120000,130000,140000]
}
df = pd.DataFrame(data)
print(df)

#apply k mean
kmeans=KMeans(n_clusters=3)
kmeans.fit(df)

#get cluster labels
labels=kmeans.labels_
print(labels)

#cluster 0-> young
#cluster 1-> income
#cluster 2-> middle group

#plot clusters

#visualisation
plt.scatter(df["age"], df["income"], c=labels)
plt.xlabel("age")
plt.ylabel("income")
plt.title("k mean clustering customer data")
plt.show()

#show centroids
centroids = kmeans.cluster_centers_
print(centroids)

plt.scatter(df["age"], df["income"], c=labels)
plt.scatter(centroids[:,0],centroids[:,1],c="red",marker="x")
plt.xlabel("age")
plt.ylabel("income")
plt.title("k mean clustering customer data")
plt.show()