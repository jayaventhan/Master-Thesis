import numpy as np

def appendVectors3D(v1, v2):
    # Ensure v1 and v2 are at least 2D arrays


    v1 = np.atleast_2d(v1)
    v2 = np.atleast_2d(v2)

    # If v1 or v2 is 2D, add a third dimension
    if v1.ndim == 2:
        v1 = v1[np.newaxis, :, :]
    if v2.ndim == 2:
        v2 = v2[np.newaxis, :, :]

        # Get the dimensions of the input vectors
    planes1, rows1, columns1 = v1.shape
    planes2, rows2, columns2 = v2.shape

    # Use complex128 to preserve complex numbers
    dtype = np.complex128

    # Determine the size of the resulting matrix
    max_rows = max(rows1, rows2)
    max_columns = max(columns1, columns2)
    total_planes = planes1 + planes2

    # Initialize the resulting matrix with zeros
    matrix = np.zeros(( total_planes, max_rows, max_columns), dtype = np.complex128)

    # Fill in the values from vector1
    matrix[:planes1, :rows1, :columns1] = v1

    # Fill in the values from vector2
    matrix[planes1:total_planes, :rows2, :columns2] = v2

    return matrix

