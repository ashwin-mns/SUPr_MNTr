# what is machine learning?

    #machine learning is a subset of artificial intelligence that involves the use of algorithms and statistical models to enable a system to improve its performance on a specific task over time.

# Traditonal vs ML

    #1. traditional model:

        #traditional model is used for simple problems
        #it is used for problems where we have clear rules
        #it is used for problems where we have less data

        #eg) if height > 5ft => eligible for job
        #eg) if age > 18 => eligible for voting
        #eg) if marks > 50 => pass


    #2. Modern model:

        #modern model is used for complex problems
        #it is used for problems where we have unclear rules
        #it is used for problems where we have large data


# ML tries to unedrstand pattern in data and make predictions

    # eg) study hours: 1 2 3 4 5
    #     marks :30 40 50 60 70
    #     marks = 10*hours +20

# types of machinelearning

    #1. supervised learning    :we train the model using labelled data
        
        #types:
        # 1.1 regression     : predicting the number(predicting sal)

import numpy as np                                #importing numpy (numpy is used for numerical operations)
                                                  #eg) array,matrix,vector,scalar,tensor,multidimensional array

import pandas as pd                               #importing pandas (pandas is used for data manipulation)
                                                  #eg) dataframe,series,csv,excel,json,sql,html

import matplotlib.pyplot as plt                   #importing matplotlib (matplotlib is used for data visualization)
                                                  #eg) plotting,charting,histograms,bar charts,pie charts,scatter plots,line plots

from sklearn.linear_model import LinearRegression #importing linear regression (linear regression is used to predit a continous
                                                  # numerical value based on more than one input)
                                                  #eg) predicting salary based on experience,education,skills etc

x=np.array([1,2,3,4,5]).reshape(-1,1)             #input (hours studied) 
                                                  #reshape(-1,1) is used to convert 1d array to 2d array
y=np.array([30,40,50,60,70])                      #output (marks)

model=LinearRegression()                          #creating model

model.fit(x,y)                                    #training model (it defines the best fit line for the given data)
                                                  #it finds the slope and intercept of the best fit line

predicted=model.predict([[9]])                    #predicting marks for 9 hours
print("predicted marks:",predicted)               #predicted marks for 9 hours


plt.scatter(x,y)                                  #scatter plot (this command will plot the points)
plt.plot(x,model.predict(x), color='red')         #line plot    (this command will plot the line)
plt.xlabel("hours")                               #x label      (this command will label the x axis)
plt.ylabel("marks")                               #y label      (this command will label the y axis)
plt.show()                                        #show plot    (this command will show the plot)


        # 1.2 classification : predicting the category (spam or not spam)


    
    # 2. unsupervised learning  :we train the model using unlabelled data
    
        # 2.1 clustering  : grouping similar data points

        #K-means clustering : grouping similar data points

from sklearn.cluster import KMeans                                                #importing kmeans    (kmeans is used to group similar data points)
X=np.array([[1,2],[2,3],[3,4],[8,7],[9,8],[10,9]])                                #input               (it is a 2d array)

kmean= KMeans(n_clusters=2)                                                       #creating model      (n_clusters is the number of clusters)
kmean.fit(X)                                                                      #training model      (it will group the data points into clusters)
labels=kmean.predict(X)                                                           #predicting clusters (it will predict the cluster for each data point)

plt.scatter(X[:,0],X[:,1],c=labels)                                               #scatter plot        (this command will plot the points)
plt.scatter(kmean.cluster_centers_[:,0],kmean.cluster_centers_[:,1],color='red')  #plotting centers    (it will plot the center of the clusters)
plt.show()                                                                        #show plot           (this command will show the plot)

print("clusters:",kmean.labels_)                                                  #clusters            (it will print the cluster for each data point)

        # 2.2) association : finding relationships between data points

            #eg) market basket analysis
            #if customer buys bread => also buys butter
            #if customer buys milk => also buys eggs
            #if customer buys bread and milk => also buys eggs and butter
    
    # 3. reinforcement learning :we train the model using rewards and punishments
    #TRIAL + ERROR +REWARD

        #components: agent, environment, acti9on, reward, policy

        #eg) robot learning to walk
            #agent: robot
            #environment: floor
            #action: move leg
            #reward: +1 for moving forward, -1 for falling
            #policy: strategy to move leg
            #if robot moves forward => reward +1
            #if robot falls => reward -1
            #robot learns to move forward to maximize reward