import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans,AgglomerativeClustering

df=pd.read_csv('Mall_Customers.csv')
df.head()

x = df[['Annual Income (k$)', 'Spending Score (1-100)']]

scaler=StandardScaler()
x_scaled=scaler.fit_transform(x)

r=[]
a=[]
for i in range(1,11):
  a.append(i)
  m=KMeans(n_clusters=i,random_state=42,n_init=10)
  m.fit(x)
  r.append(m.inertia_)
plt.plot(a,r)

k=5
m1=KMeans(n_clusters=k,random_state=42,n_init=10)
p1=m1.fit_predict(x_scaled)
plt.scatter(x_scaled[:,0],x_scaled[:,1],c=p1)
plt.scatter(m1.cluster_centers_[:,0],m1.cluster_centers_[:,1],marker='X',c='red')

plt.show()

k=5
m2=AgglomerativeClustering(n_clusters=k,linkage='ward')
p2=m2.fit_predict(x_scaled)
plt.scatter(x_scaled[:,0],x_scaled[:,1],c=p2)

from scipy.cluster.hierarchy import dendrogram, linkage

dendrogram(linkage(x_scaled, method='ward'))
plt.show()
