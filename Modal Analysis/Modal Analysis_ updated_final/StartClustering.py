import numpy as np
import matplotlib as plt
from Cluster import Cluster
from appendVectors import appendVectors
from appendVectors3D import appendVectors3D

def StartClustering(results, settings):

    # Organize Frequenies, Damping and Order as vectors
    # Modeshapes originally sorted  with order as third dimension and order as second dimension.
    # Reordering with orders as third dimension

    if settings['mtn']['use'] == "yes":
        Freq = results['mtn_frequency']
        Damp = results['mtn_damping']
        ModeShapes = np.transpose(results['mtn_modeshapes'], axes=[2, 1, 0])
    else:

        Freq = results['fall_red']
        Freq = Freq.reshape(settings['maxorder'], (int(Freq.size / settings['maxorder'])))
        Damp = results['Dall_red']
        Damp = Damp.reshape(settings['maxorder'], (int(Freq.size / settings['maxorder'])))
        ModeShapes = np.transpose(results['Mall_red'], axes=[2, 1, 0])

    # Arrange orders like frequency values
    Order = np.arange(1, Freq.shape[0] + 1)
    Order = np.tile(Order[:, np.newaxis], (1, Freq.shape[1]))

    # Rearrange data into vectors.
    # Modeshapes reshaped to match the order of poles in Freq and Damp (reason for reshaping modeshapes previously).
    # Columns in ModeShapes now represents channels, each row is one pole.
    num_elements = Freq.shape[0] * Freq.shape[1]
    Damp = Damp.T
    Freq = Freq.T
    Freq = np.reshape(Freq, (1, num_elements))
    Damp = np.reshape(Damp, (1, num_elements))

    max_channel = max(settings['channel'])
    no_of_chan =max_channel
    ModeShapes_final = np.empty((no_of_chan, 0))

    for i in range(ModeShapes.shape[0]):
        row_3d = ModeShapes[i]
        row_2d = row_3d.reshape(no_of_chan, -1)
        ModeShapes_final = np.hstack((ModeShapes_final, row_2d))

    ModeShapes = ModeShapes_final
    Order = Order.T
    Order = np.reshape(Order, (1, num_elements))

    # Organize clustering and regions of clustering.
    # Divide frequency axis into 10 segments -> Faster (hierarchical)clustering
    maxFreq = np.ceil(np.max(Freq))
    minFreq = np.floor(np.min(Freq))
    border = np.linspace(minFreq, maxFreq, 10)
    step = border[1] - border[0]

    foundClusterOrders = None
    foundClusterFreqs = None
    foundClusterDamps = None
    foundClusterModeShapes = None

    # Internal option to preselect cluster. Currently not active
    chooseFrequencies = 0
    if chooseFrequencies:
        plt.plot(Freq, Order, 'k.')
        probable_frequencies = plt.ginput()
        plt.close('all')
        probableFrequencies = []
    else:
        probableFrequencies = []

    # Iterate over all segments
    for i in range(0,9):
        # Define current frequency range
        if i == 0:
            freqRange = [minFreq, border[i + 1] + 0.1 * step]
        elif i == 8:
            freqRange = [border[i] - 0.1 * step, border[i + 1]]
        else:
            freqRange = [border[i] - 0.1 * step, border[i + 1] + 0.1 * step]

        # Find all datapoints in that range and arrange datas matrix for clustering
        ind1 = np.where(Freq >= freqRange[0])[1]
        ind2 = np.where(Freq < freqRange[1])[1]
        ind = np.intersect1d(ind1, ind2)
        data = np.column_stack(( np.conjugate(Order[0,ind].T), np.conjugate(Freq[0,ind].T),  np.conjugate(Damp[0,ind].T),  np.conj(ModeShapes[:,ind].T)))

        # Start clustering
        if data.shape[0] > 1:
            clusterOrders, clusterFreqs, clusterDamps, clusterModeShapes = Cluster(data, np.max(Order), settings,
                                                                                       probableFrequencies,i+1)

        # Append all found clusters
        # Functions to merge vectors of different lengths with zero padding
        foundClusterOrders = appendVectors(foundClusterOrders, clusterOrders)
        foundClusterFreqs = appendVectors(foundClusterFreqs, clusterFreqs)
        foundClusterDamps = appendVectors(foundClusterDamps, clusterDamps)

        if len(clusterFreqs) > 0:
            if foundClusterModeShapes is None or len(foundClusterModeShapes) == 0:
                foundClusterModeShapes = clusterModeShapes
            else:
                # Store mode shapes in 3D vector
                foundClusterModeShapes = appendVectors3D(foundClusterModeShapes, clusterModeShapes)


    # Save resultsing clusters in a dictionary
    results["FoundFrequencies"] = foundClusterFreqs
    results["FoundDampings"] = foundClusterDamps
    results["FoundOrders"] = foundClusterOrders
    results["FoundModeShapes"] = foundClusterModeShapes

    # Remove double entries
    # Due to overlapping segments some eigen frequencies can be found multiple times
    rmCols = []

    for i in range(results['FoundFrequencies'].shape[1] - 1):
        for j in range(i + 1, results['FoundFrequencies'].shape[1]):
            # Convert None to np.nan and non-numeric to np.nan
            freq_i = np.array([float(x) if x is not None and isinstance(x, (int, float)) else np.nan for x in
                               results['FoundFrequencies'][:, i]])
            freq_j = np.array([float(x) if x is not None and isinstance(x, (int, float)) else np.nan for x in
                               results['FoundFrequencies'][:, j]])
            damp_i = np.array([float(x) if x is not None and isinstance(x, (int, float)) else np.nan for x in
                               results['FoundDampings'][:, i]])
            damp_j = np.array([float(x) if x is not None and isinstance(x, (int, float)) else np.nan for x in
                               results['FoundDampings'][:, j]])
            order_i = np.array([float(x) if x is not None and isinstance(x, (int, float)) else np.nan for x in
                                results['FoundOrders'][:, i]])
            order_j = np.array([float(x) if x is not None and isinstance(x, (int, float)) else np.nan for x in
                                results['FoundOrders'][:, j]])

            # Remove NaN values before intersection
            freq_i = freq_i[~np.isnan(freq_i)]
            freq_j = freq_j[~np.isnan(freq_j)]
            damp_i = damp_i[~np.isnan(damp_i)]
            damp_j = damp_j[~np.isnan(damp_j)]
            order_i = order_i[~np.isnan(order_i)]
            order_j = order_j[~np.isnan(order_j)]

            # Intersect returns all poles that are the same in both compared
            # eigen frequencies. f2, d2, o2 are indices of double poles in entry
            # with index j

            f2 = np.intersect1d(freq_i, freq_j, return_indices=True)[2]
            d2 = np.intersect1d(damp_i, damp_j, return_indices=True)[2]
            o2 = np.intersect1d(order_i, order_j, return_indices=True)[2]

            # If min 30% of entries are identical, a frequency is recognized as the same
            if len(f2) > 0.3 * results['FoundFrequencies'].shape[0]:
                results['FoundFrequencies'][:, j] = np.nan
                results['FoundDampings'][:, j] = np.nan
                results['FoundOrders'][:, j] = np.nan
                rmCols.append(j)

    # Function to check if a column should be kept
    def is_valid_column(column):
        column = np.array(column)
        if np.issubdtype(column.dtype, np.number):
            return not (np.isnan(column).all() or (column == 0).all())
        elif column.dtype == object:
            return not (
                np.all([x is None or x == '' or (isinstance(x, (int, float)) and np.isnan(x)) for x in column]))
        else:
            return True

    def get_unique_columns(data):
        # Convert None to np.nan
        data = np.array([[np.nan if x is None else x for x in col] for col in data.T]).T

        # Round non-nan values
        rounded_data = np.where(np.isnan(data), data, np.round(data, decimals=6))

        # Get unique columns
        _, unique_indices = np.unique(rounded_data, axis=1, return_index=True)
        return np.sort(unique_indices)

    # Get the number of columns
    num_columns = results['FoundFrequencies'].shape[1]

    # Create a mask for valid columns
    valid_columns = np.array([
        is_valid_column(results['FoundFrequencies'][:, i]) and
        is_valid_column(results['FoundDampings'][:, i]) and
        is_valid_column(results['FoundOrders'][:, i])
        for i in range(num_columns)
    ])

    # Get unique column indices for each result
    freq_unique = get_unique_columns(results['FoundFrequencies'])
    damp_unique = get_unique_columns(results['FoundDampings'])
    order_unique = get_unique_columns(results['FoundOrders'])

    # Combine unique indices and valid columns
    unique_valid_columns = np.intersect1d(np.intersect1d(freq_unique, damp_unique), order_unique)
    final_valid_columns = np.intersect1d(unique_valid_columns, np.where(valid_columns)[0])

    # Apply the mask to each result
    results['FoundFrequencies'] = results['FoundFrequencies'][:, final_valid_columns]
    results['FoundDampings'] = results['FoundDampings'][:, final_valid_columns]
    results['FoundOrders'] = results['FoundOrders'][:, final_valid_columns]

    def get_valid_planes_for_modeshapes(modeshapes):
        valid_planes = []
        seen_columns = set()
        for i in range(modeshapes.shape[0]):
            column = tuple(modeshapes[i, :, :].flatten())  # Convert 2D slice to tuple for hashing
            if column not in seen_columns and not np.all(
                    np.isnan(column) | (np.array(column) == 0) | (np.array(column) == None)):
                valid_planes.append(i)
                seen_columns.add(column)
        return valid_planes

    # Handle FoundModeShapes separately
    if results['FoundModeShapes'].size > 0:
        valid_planes = get_valid_planes_for_modeshapes(results['FoundModeShapes'])
        results['FoundModeShapes'] = results['FoundModeShapes'][valid_planes, :, :]

    # Update the number of found frequencies
    results['NumberOfFoundFrequencies'] = results['FoundFrequencies'].shape[1]

    return results