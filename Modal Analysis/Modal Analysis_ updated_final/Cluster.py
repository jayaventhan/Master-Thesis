import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

# Function for hierarchical clustering of modal analysis data
def Cluster(data, maxOrder, settings, probableFrequencies,iteratioNum):
    # Global variables used in custom clustering criterion (ClusterCriterion)
    # global ClusteringFreqTol, ClusteringDampTol

    #global ClusteringFreqTol, ClusteringDampTol
    ClusteringFreqTol = settings["clustering"]["freqTol"]
    ClusteringDampTol = settings["clustering"]["dampTol"]


    # Get linkage data
    #no_of_chan = settings['channel'].replace(" ", "")
    max_channel = max(settings['channel'])
    N = max_channel
    M = data.shape[1]

    # Mode shapes need to be split. Function does not accept complex input
    linkage_data= np.real(np.column_stack([data[:, 1], data[:, 2], np.real(data[:, M-N:M]), np.imag(data[:, M-N:M])]))

    Linkages = linkage(linkage_data, method='average', metric=ClusterCriterion)

    #Get cluster from Linkages according to custom distance criterion
    C = fcluster(Linkages, t=2, criterion='distance')
    C = C[:, np.newaxis]

    # Arrange data according to clustering
    Cluster_Orders, Cluster_Freqs, Cluster_Damps, Cluster_ModeShapes = getClusters(C, data, M, N, maxOrder)

    # Check if previously chosen frequencies are found
    if len(probableFrequencies) == 0:
        ok = 1
    else:
        ok = 0

        minFreq = np.min(data[:, 1])
        maxFreq = np.max(data[:, 1])
        relFreqMin = np.where(probableFrequencies <= maxFreq)[0]
        relFreqMax = np.where(probableFrequencies >= minFreq)[0]
        relFreq = np.intersect1d(relFreqMin, relFreqMax)
        probableFrequencies = probableFrequencies[relFreq]

    # If not recluster data to try to get missing frequencies using maxClust criterion
    while not ok:
        checkForFreqs = []

        means = np.array([np.mean(np.trim_zeros(Cluster_Freqs[:, j])) for j in range(Cluster_Freqs.shape[1])])

        for k in range(len(probableFrequencies)):
            test = np.abs(means - probableFrequencies[k]) / probableFrequencies[k]
            if np.min(test) <= 0.1:
                checkForFreqs.append(1)
            else:
                checkForFreqs.append(0)

        if np.any(checkForFreqs):
            ok = 1
        else:
            C = fcluster(Linkages, t=len(probableFrequencies), criterion='maxclust')
            Cluster_Orders, Cluster_Freqs, Cluster_Damps, Cluster_ModeShapes = getClusters(C, data, M, N, maxOrder)

    order = Cluster_Orders
    freq = Cluster_Freqs
    damp = Cluster_Damps
    modeshapes = Cluster_ModeShapes

    return order, freq, damp, modeshapes

def countMaxClusterLength(cluster_vector):
    # Convert the input list to a NumPy array
    cluster_array = np.array(cluster_vector)

    # Flatten the array if it's not 1-dimensional
    if cluster_array.ndim > 1:
        cluster_array = cluster_array.flatten()

    # Count how many poles each cluster contains
    # Get unique values and their counts
    unique, counts = np.unique(cluster_array, return_counts=True)

    # Get the maximum count
    max_count = np.max(counts)

    return max_count

def getClusters(C, data, M, N, maxOrder):
    # From data in C construct matrices that contain frequency, damping,
    # order and mode shape data according to clusters. Each column
    # represents one cluster
    Orders = data[:, 0]
    Frequencies = data[:, 1]
    Dampings = data[:, 2]
    ModeShapes = data[:, M-N:M]

    L = countMaxClusterLength(C)
    Cluster_Freqs = np.zeros((L, np.max(C)))
    Cluster_Damps = np.zeros((L, np.max(C)))
    Cluster_Orders = np.zeros((L, np.max(C)))
    Cluster_ModeShapes = np.zeros((np.max(C), L, N), dtype=complex)  # Change to complex dtype


    for c in range(1, np.max(C) + 1):  # Visualize the resulting cluster in matrix form
        # Find all poles in cluster c
        id = np.where(C == c)[0]
        Cluster_Freqs[:len(id), c - 1] = Frequencies[id]
        Cluster_Damps[:len(id), c - 1] = Dampings[id]
        Cluster_Orders[:len(id), c - 1] = Orders[id]
        Cluster_ModeShapes[c - 1,:len(id),:] = ModeShapes[id, :]

    retainedClusterFreqs = []
    retainedClusterOrders = []
    retainedClusterDamps = []
    retainedClusterModeShapes = []

    # Clear all clusters than contain less poles than defined in cut
    cut = int(np.ceil(0.6 * maxOrder))
    if Cluster_Freqs.shape[0] >= cut:
        for i in range(Cluster_Freqs.shape[1]):
            if Cluster_Freqs[cut - 1, i] != 0:
                retainedClusterFreqs.append(Cluster_Freqs[:, i])
                retainedClusterDamps.append(Cluster_Damps[:, i])
                retainedClusterOrders.append(Cluster_Orders[:, i])
                retainedClusterModeShapes.append(Cluster_ModeShapes[ i, :, :])

        # Convert lists to NumPy arrays before returning
        retainedClusterFreqs = np.array(retainedClusterFreqs).T if retainedClusterFreqs else np.empty((0, 0))
        retainedClusterDamps = np.array(retainedClusterDamps).T if retainedClusterDamps else np.empty((0, 0))
        retainedClusterOrders = np.array(retainedClusterOrders).T if retainedClusterOrders else np.empty((0, 0))

        if retainedClusterModeShapes:
            retainedClusterModeShapes = np.array(retainedClusterModeShapes).transpose(0,1,2)  # Adjust shape for output

    return (retainedClusterOrders, retainedClusterFreqs, retainedClusterDamps, retainedClusterModeShapes)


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


def ClusterCriterion(XI, XJ):
    """
    Custom cluster criterion that can be used in hierarchical clustering
    Variable XI contains the current reference(s)
    Variable XJ contains other pole(s)
    """
    XJ = np.array(XJ)
    XI = np.array(XI)

    if len(XJ.shape) >= 2:  # Number of poles
        # XJ is 2D
        N = XJ.shape
        N = N[0]
    else:
        # XJ is 1D
        N = 1

    D = []  # Distance matrix

    ClusteringFreqTol = 0.1
    ClusteringDampTol = 0.1

    # Relative tolerances
    freq_tol = ClusteringFreqTol * XI[0]
    damp_tol = ClusteringDampTol * XI[1]

    # Reconstruct mode shape from real and imaginary part
    ms1 = XI[2] + 1j * XI[3]


    for m in range(N):
        if len(np.array(XJ).shape) == 1:
            dist_freq = (XI[0] - XJ[0])  # Distance in frequency
            dist_damp = (XI[1] - XJ[1])  # Distance in damping
            # MAC value of two mode shapes
            ms2 = XJ[2] + 1j * XJ[3]

        else:
            dist_freq = (XI[0] - XJ[m, 0])  # Distance in frequency
            dist_damp = (XI[1] - XJ[m, 1])  # Distance in damping
            ms2 = XJ[m, 2] + 1j * XJ[m, 3]

        numerator = np.abs(np.vdot(ms1, ms2))**2
        denominator = (np.vdot(ms1, ms1) * np.vdot(ms2, ms2))

        if denominator == 0:
            MAC=0
        else:
            MAC = numerator / denominator

        # If MAC value too small, set distance to 3. This will prevent these poles from being in the same cluster
        if MAC >= 0.3:
            distance = ((dist_freq ** 2) / (freq_tol ** 2)) + ((dist_damp ** 2) / (damp_tol ** 2))
            a=1
        else:
            distance = 3

        D.append(distance)

    return np.array(D, dtype=float)