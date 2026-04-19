import numpy as np

# Create a sample matrix
matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

# Compute the SVD
U, S, VT = np.linalg.svd(matrix)

# U, S, and VT are the resulting matrices from SVD
print('U matrix:')
print(U)

print('Singular values (S):')
print(S)

print('V transpose matrix:')
print(VT)