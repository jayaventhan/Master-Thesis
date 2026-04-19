import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import matplotlib.pyplot as plt

# Define input data
linkage_data = np.array([
    [1.2, 0.8, 2.1, 1.5],
    [0.9, 1.3, 1.8, 2.0],
    [2.3, 1.7, 0.7, 1.1],
    [1.5, 2.2, 1.0, 0.6],
    [0.5, 1.9, 2.5, 1.4],
    [1.8, 0.4, 1.6, 2.3]
])

# Define custom distance function
def CustomDistance(xi, xj):
    if xi.ndim == 1 and xj.ndim == 2:
        return np.sqrt((xi[0] - xj[:, 0])**2 + (xi[-1] - xj[:, -1])**2)
    else:
        return np.sqrt((xi[0] - xj[0])**2 + (xi[-1] - xj[-1])**2)

# Perform hierarchical clustering
Linkages = linkage(linkage_data, method='average', metric=CustomDistance)

# Form clusters using a cutoff distance of 2
C = fcluster(Linkages, t=2, criterion='distance')

# Display the linkage matrix and clusters
print('Linkage matrix:')
print(Linkages)
print('\nClusters:')
print(C)

# Plot dendrogram
plt.figure(figsize=(10, 7))
dendrogram(Linkages)
plt.axhline(y=2, color='r', linestyle='--')  # Add a horizontal line at the cutoff distance
plt.title('Hierarchical Clustering Dendrogram')
plt.show()