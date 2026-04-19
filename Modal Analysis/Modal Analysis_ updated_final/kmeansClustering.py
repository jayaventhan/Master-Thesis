import numpy as np
from scipy.cluster.vq import kmeans
from scipy.spatial.distance import mahalanobis

def kmeansClustering(results, settings):
    # Organize Frequencies, Damping, and Order as vectors
    if settings["mtn"]["use"] == "yes":
        Freq = results["mtn_frequency"]
        Damp = results["mtn_damping"]
        ModeShapes = np.transpose(results["mtn_modeshapes"], (0, 2, 1))
    else:
        Freq = results["fall_red"]
        Damp = results["Dall_red"]
        ModeShapes = np.transpose(results["Mall_red"], (0, 2, 1))

    Order = np.arange(1, Freq.shape[0] + 1)
    Order = np.tile(Order, (1, Freq.shape[1]))

    # Rearrange data into vectors
    num_elements = Freq.shape[0] * Freq.shape[1]
    Freq = Freq.reshape((num_elements, 1)).T
    Damp = Damp.reshape((num_elements, 1)).T
    ModeShapes = ModeShapes.reshape((ModeShapes.shape[0], -1))
    Order = Order.reshape((num_elements, 1))

    # If enabled, use the clustering results from previous calculation
    if settings["clustering"]["reuse"] == 'yes':
        kmFreqs = settings["clustering"]["kmFreq"]
        kmDamps = settings["clustering"]["kmDamp"]
    else:
        # Get initial positions and number of clusters by user input
        kmFreqs, kmDamps = [], []
        # Add user input logic here to populate kmFreqs and kmDamps lists

    # Remove entries far away from given initial positions
    tolF = 0.1
    tolD = 1.5

    keep = np.zeros(Freq.shape)
    for k in range(len(kmFreqs)):
        tmp1 = Freq < kmFreqs[k] + tolF
        tmp2 = Freq > kmFreqs[k] - tolF
        tmpF = np.logical_and(tmp1, tmp2)

        tmp3 = Damp < (1 + tolD) * kmDamps[k]
        tmp4 = Damp > (1 - tolD) * kmDamps[k]
        tmpD = np.logical_and(tmp3, tmp4)

        tmp = np.logical_and(tmpF, tmpD)

        keep = np.logical_or(keep, tmp)

    # Arrange corresponding data for clustering
    Freq = Freq[keep]
    Damp = Damp[keep]
    Order = Order[keep]
    ModeShapes = ModeShapes[:, keep]

    # kmeans clustering
    data = np.column_stack((Freq, Damp))
    centroids, idx = kmeans(data, len(kmFreqs), init=np.column_stack((kmFreqs, kmDamps)))

    settings["clustering"]["kmFreq"] = centroids[:, 0]
    settings["clustering"]["kmDamp"] = centroids[:, 1]

    results["FoundFrequencies"] = np.zeros((len(Freq), len(kmFreqs)))
    results["FoundDampings"] = np.zeros((len(Freq), len(kmFreqs)))
    results["FoundOrders"] = np.zeros((len(Freq), len(kmFreqs)))
    results["FoundModeShapes"] = np.zeros((len(Freq), ModeShapes.shape[1], len(kmFreqs)))

    maxNum = 0
    boundary_std = 1.5
    for k in range(len(kmFreqs)):
        ind = idx == k

        tmpF = Freq[ind]
        tmpD = Damp[ind]

        try:
            d = np.sqrt(mahalanobis(np.column_stack((tmpF, tmpD)), np.column_stack((tmpF, tmpD))))
        except:
            d = np.nan

        num = np.sum(d <= boundary_std)
        if num > maxNum:
            maxNum = num

        results["FoundFrequencies"][:num, k] = tmpF[d <= boundary_std]
        results["FoundDampings"][:num, k] = tmpD[d <= boundary_std]
        results["FoundOrders"][:num, k] = Order[d <= boundary_std]
        results["FoundModeShapes"][:num, :, k] = ModeShapes[:, d <= boundary_std]

    results["FoundFrequencies"] = results["FoundFrequencies"][:maxNum, :]
    results["FoundDampings"] = results["FoundDampings"][:maxNum, :]
    results["FoundOrders"] = results["FoundOrders"][:maxNum, :]
    results["FoundModeShapes"] = results["FoundModeShapes"][:maxNum, :, :]

    return results, settings
