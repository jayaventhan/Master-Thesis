import numpy as np

def appendVectors(v1, v2):

    # Append vector2 to vector1, if they are of different size.
    # vector1 and vector2 are column vectors 1 and vector2 will be added as another column, resulting in a new matrix
    if v1 is None or (isinstance(v1, np.ndarray) and v1.size == 0):
        return v2
    if v2 is None or (isinstance(v2, np.ndarray) and v2.size == 0):
        return v1

    # Convert to numpy arrays if they aren't already
    v1 = np.array(v1, dtype=object)
    v2 = np.array(v2, dtype=object)


    # If either array is 1D, reshape it to a column vector
    if v1.ndim == 1:
        v1 = v1.reshape(-1, 1)
    if v2.ndim == 1:
        v2 = v2.reshape(-1, 1)

    # Get the shapes
    rows1, cols1 = v1.shape
    rows2, cols2 = v2.shape

    # Determine the maximum number of rows
    max_rows = max(rows1, rows2)

    # Create a new matrix with the maximum number of rows and combined columns
    matrix = np.empty((max_rows, cols1 + cols2), dtype=object)

    # Fill in the values
    matrix[:rows1, :cols1] = v1
    matrix[:rows2, cols1:] = v2

    return matrix