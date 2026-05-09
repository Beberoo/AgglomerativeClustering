import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering

import scipy.cluster.hierarchy as shc

# UCITAVANJE DATASETA
data = pd.read_csv('CC-GENERAL.csv')

# BRISANJE ID KOLONE
data = data.drop('CUST_ID', axis=1)

# POPUNJAVANJE MISSING VALUES
data = data.ffill()

# SKALIRANJE PODATAKA
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# NORMALIZACIJA
normalized_data = normalize(scaled_data)

# PCA - SMANJENJE DIMENZIJA NA 2
pca = PCA(n_components=2)

pca_data = pca.fit_transform(normalized_data)

pca_data = pd.DataFrame(pca_data, columns=['P1', 'P2'])

# DENDROGRAM
plt.figure(figsize=(10, 7))

plt.title("Dendrogram")

dendrogram = shc.dendrogram(
    shc.linkage(pca_data, method='ward')
)

plt.show()

# AGGLOMERATIVE CLUSTERING
model = AgglomerativeClustering(
    n_clusters=2,
    linkage='ward'
)

labels = model.fit_predict(pca_data)

# CRTANJE KLASTERA
plt.figure(figsize=(8, 8))

plt.scatter(
    pca_data['P1'],
    pca_data['P2'],
    c=labels
)

plt.title("Agglomerative Clustering")

plt.xlabel("P1")
plt.ylabel("P2")

plt.show()