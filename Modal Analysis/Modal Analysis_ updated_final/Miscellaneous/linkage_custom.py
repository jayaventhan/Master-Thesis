import numpy as np
import warnings
import scipy.cluster.hierarchy as sch

def linkage_custom(Y, method=None, pdistArg=None, *varargin):
    # Check for size and type of input
    if method is not None:
        method = str(method)

    if pdistArg is not None:
        pdistArg = str(pdistArg)

    if varargin:
        varargin = [str(arg) for arg in varargin]

    k, n = Y.shape
    m = np.ceil(np.sqrt(2 * n))

    if k > 1:  # data matrix input
        if method is None:
            method = 'single'
        if pdistArg is None:
            pdistArg = 'euclidean'
        nargs = 3
    else:  # distance matrix input or bad input
        nargs = len(varargin)

    if nargs >= 3:  # should be data input
        if k == 1 and m * (m - 1) / 2 == n:
            warnings.warn('stats:linkage:CallingPDIST')
        if k < 2:
            raise ValueError('stats:linkage:TooFewDistances')
        passX = True  # the input is the data matrix.

        if isinstance(pdistArg, str) or callable(pdistArg):
            pdistArg = [pdistArg]
        elif not isinstance(pdistArg, list):
            raise ValueError('stats:linkage:BadPdistArgs')
    else:  # should be distance input
        passX = False
        if n < 1:
            raise ValueError('stats:linkage:TooFewDistances')
        if k != 1 or m * (m - 1) / 2 != n:
            raise ValueError('stats:linkage:BadSize')

    # Select appropriate method
    if nargs == 1:  # set default switch to be 'si'
        methodStr = 'single'
    else:
        methods = {
            'single': 'si',
            'complete': 'co',
            'average': 'av',
            'weighted': 'we',
            'centroid': 'ce',
            'median': 'me',
            'ward''s': 'in',

        }

        if method in methods:
            methodStr = methods[method]
        else:
            raise ValueError('Invalid method argument')

    method = methodStr[:2]

    # The recursive distance updates for the three methods 'centroid', 'median',
    # and 'ward' only make sense when the distance matrix contains Euclidean
    # distances (which will be squared) or the distance metric is Euclidean
    nonEuc = False
    isCeMeWa = False

    if method in ('ce', 'me', 'wa'):
        isCeMeWa = True

        if not passX:  # The distance matrix is passed
            if (not np.all(np.isfinite(Y))) or (not iseuclidean(Y)):
                warnings.warn(f'stats:linkage:NotEuclideanMatrix {methodStr}')
        else:  # the data matrix is passed
            if pdistArg:
                if not isinstance(pdistArg[0], str):
                    nonEuc = True
                else:
                    distMethods = ['euclidean', 'minkowski', 'mahalanobis']
                    i = [idx for idx, val in enumerate(distMethods) if pdistArg[0].startswith(val)]
                    if len(i) > 1:
                        raise ValueError(f'stats:linkage:BadDistance {pdistArg[0]}')
                    elif not i or i[0] == 2 or (i[0] == 1 and len(pdistArg) != 1) or (
                            i[0] == 1 and not isinstance(pdistArg[1], int) and pdistArg[1] != 2):
                        nonEuc = True

            if nonEuc:
                warnings.warn(f'stats:linkage:NotEuclideanMethod {methodStr}')

    # Parse the memory-efficient option 'Savememory'
    memEff = None
    if 'savememory' in varargin:
        memEff = 'on' if varargin[varargin.index('savememory') + 1] == 'on' else 'off'

    # The memory-efficient option can be valid only when the following three
    # conditions are satisfied:
    # * The first input argument is a data matrix
    # * The linkage is either 'centroid,' 'median,' or 'ward.'
    # * The distance metric is Euclidean
    if passX and isCeMeWa and not nonEuc:
        if memEff is None:  # Set the default choice for memEff
            memEff = True if n <= 20 else False
            try:
                tempDistMat = np.zeros((1, k * (k - 1) // 2), dtype=Y.dtype)
            except MemoryError:
                memEff = True
            tempDistMat = None

    else:
        if memEff is not None and memEff:
            warnings.warn('stats:linkage:IgnoringMemEff')
        memEff = False

    # Call the relevant function
    if passX:
        if memEff:
            if passX:
                if memEff:
                    # Call the memory efficient algorithm
                    Z = sch.linkage(Y.T, method='single', metric='euclidean')
                else:
                    Z = sch.linkage(Y, method=method, metric=pdistArg, optimal_ordering=memEff)
            else:
                Z = sch.linkage(Y, method=method)
    if method in ('av', 'wa', 'co', 'we'):
        # if 'ave','ward', 'com' or 'weighted average' is used, we need to
        # re-arrange the rows in Z matrix by sorting the third rows of Z matrix.
        Z = rearrange(Z)

    # Check if the tree is monotonic and warn if not.  Z is built so that the rows
    # are in non-decreasing height order, thus we can look at the heights in order
    # to determine monotonicity, rather than having to explicitly compare each parent
    # with its children.
    zdiff = np.diff(Z[:, 2])
    if any(zdiff < 0):
        # With distances that are computed recursively (average, weighted, median,
        # centroid, ward's), errors can accumulate.  Two nodes that are really
        # at the same height in the tree may have had their heights calculated in
        # different ways, making them differ by +/- small amounts.  Make sure that
        # doesn't produce false non-monotonicity warnings.
        negLocs = np.where(zdiff < 0)[0]
        if any(np.abs(zdiff[negLocs]) > np.finfo(float).eps * 10):  # eps(the larger of the two values)
            warnings.warn('stats:linkage:NonMonotonicTree ' + methodStr)

    return Z

def rearrange(Z):
    # Get indices to sort Z
    # Make sure the last row of Z won't be moved to any other rows.
    idx = np.argsort(Z[:-1, 2])
    nrows = Z.shape[0]
    idx = np.append(idx, nrows)

    # Get indices in the reverse direction
    revidx = np.zeros_like(idx)
    revidx[idx] = np.arange(len(idx))

    # Get vector of desired cluster numbers for Z2
    v2 = np.concatenate((np.arange(1, nrows + 2), nrows + 1 + revidx))

    # Put Z2 into sorted order, without renumbering the clusters
    Z = Z[idx, :]

    # Renumber the clusters
    Z[:, :2] = v2[Z[:, :2] - 1]

    # Make sure the lower-numbered cluster is in column 1
    t = Z[:, 0] > Z[:, 1]
    Z[t, :2] = Z[t, [1, 0]]

    # is Z in chronological order?
    if np.any(np.max(Z[:, :2], axis=1) > np.arange(nrows + 1, 2 * nrows + 1)):
        Z = fixnonchronologicalZ(Z)

    return Z

def fixnonchronologicalZ(Z):
    # Fixes a binary tree that has branches defined in a non-chronological order

    nl = Z.shape[0] + 1  # number of leaves
    nb = Z.shape[0]  # number of branches
    last = nl  # last defined node, we start only with leaves

    for i in range(nb - 1):
        tn = nl + i  # this node
        if np.any(Z[i, [0, 1]] > last):
            # this node (tn) uses nodes not defined yet, find a node (h) that
            # does use nodes already defined so we can interchange them:
            h = np.where(np.all(Z[i + 1:, [0, 1]] <= last, axis=1))[0][0] + i
            # change nodes:
            Z[[i, h], :] = Z[[h, i], :]
            nn = nl + h  # new node
            # change references to such nodes
            to_nn = np.where(Z[:2 * nb] == tn)[0][0]
            to_tn = np.where(Z[:2 * nb] == nn)[0][0]
            Z[to_nn] = nn
            Z[to_tn] = tn

    return Z

def iseuclidean(D):
    # ISEUCLIDEAN Is a distance matrix Euclidean?
    # T = ISEUCLIDEAN(D) returns a logical indicating whether or not the
    # dissimilarity matrix D is a Euclidean distance matrix.

    n, m = D.shape
    del_value = 10 * np.finfo(D.dtype).eps

    # lower triangle form for D
    if n == 1:
        # make sure it's a valid dissimilarity matrix
        n = int(np.ceil(np.sqrt(2 * m)))  # (1+sqrt(1+8*m))/2, but works for large m
        if n * (n - 1) / 2 == m and np.all(D >= 0):
            D = squareform(D)
        else:
            print("Not a valid dissimilarity matrix")
            return False

    # full matrix form, make sure it's a valid dissimilarity matrix
    elif n != m or np.any(D < 0) or np.any(np.abs(D - D.T) > del_value * np.max(np.max(D))) or np.any(
            np.diag(D) > del_value):
        print("Not a valid dissimilarity matrix")
        return False

    P = np.eye(n) - np.tile(1 / n, (n, n))
    B = np.dot(np.dot(P, -0.5 * D * D), P)
    g = np.linalg.eigvals((B + B.T) / 2)  # guard against spurious complex e-vals from roundoff
    t = np.all(
        -np.finfo(g.dtype).eps ** (3 / 4) * np.max(np.abs(g)) <= g)  # all non-negative eigenvals (within roundoff)?

    return t

def squareform(Y, direction=None):
    """
    Reformat a distance matrix between upper triangular and square form.

    Parameters:
    - Y: numpy.ndarray
        The input distance matrix as a square matrix or a condensed vector.
    - direction: str, optional
        Specifies the conversion direction. Use 'tovector' to convert a square matrix to a condensed vector
        or 'tomatrix' to convert a condensed vector to a square matrix.

    Returns:
    - Z: numpy.ndarray
        The reformatted distance matrix.
    """
    if direction is None:
        if Y.ndim == 1:
            direction = 'tomatrix'
        else:
            direction = 'tovector'

    m, n = Y.shape

    if direction == 'tomatrix':
        if not np.issubdtype(Y.dtype, np.number) and not np.issubdtype(Y.dtype, np.bool_):
            raise ValueError("Input Y must be numeric or boolean")

        if m != 1:
            Y = Y.T
            n, m = m, n

        m = int(np.ceil(np.sqrt(2 * n)))
        if m * (m - 1) // 2 != n:
            raise ValueError("Invalid vector size")

        Z = np.zeros((m, m), dtype=Y.dtype)

        if m > 1:
            Z[np.tril_indices(m, k=-1)] = Y
            Z = Z + Z.T

    elif direction == 'tovector':
        if m != n or not np.all(np.diag(Y) == 0):
            raise ValueError("Input Y must be a square matrix with zeros along the diagonal")

        Z = Y[np.tril_indices(n, k=-1)]
        Z = Z.ravel()  # Force to a 1D array, even if empty

    else:
        raise ValueError("Invalid direction argument. Use 'tovector' or 'tomatrix'.")

    return Z


