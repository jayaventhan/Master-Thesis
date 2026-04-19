import numpy as np
import scipy.stats


def statistics(results, timedata):
    freq = np.array(results['FoundFrequencies'], dtype=float)
    damp = np.array(results['FoundDampings'], dtype=float)

    ind = freq == 0
    freq[ind] = np.nan
    damp[ind] = np.nan

    results['statistics'] = {}

    results['statistics']['frequency'] = {}
    results['statistics']['damping'] = {}

    results['statistics']['frequency']['mean'] = np.nanmean(freq, axis=0)  # Computing column-wise mean
    results['statistics']['frequency']['std'] = np.nanstd(freq, axis=0, ddof=1)  # Computing column-wise std deviation

    results['statistics']['damping']['mean'] = np.nanmean(damp, axis=0)  # Computing column-wise mean
    results['statistics']['damping']['std'] = np.nanstd(damp, axis=0, ddof=1)  # Computing column-wise std deviation

    # Reordering based on mean frequencies
    if len(results['FoundFrequencies']) > 0:
        sorted_indices = np.argsort(results['statistics']['frequency']['mean'])

        results['statistics']['frequency']['mean'] = results['statistics']['frequency']['mean']
        results['statistics']['frequency']['std'] = results['statistics']['frequency']['std'][sorted_indices]

        results['statistics']['damping']['mean'] = results['statistics']['damping']['mean'][sorted_indices]
        results['statistics']['damping']['std'] = results['statistics']['damping']['std'][sorted_indices]

        results['FoundFrequencies'] = results['FoundFrequencies'][:,sorted_indices]
        results['FoundDampings'] = results['FoundDampings'][:,sorted_indices]
        results['FoundOrders'] = results['FoundOrders'][:,sorted_indices]
        results['FoundModeShapes'] = results['FoundModeShapes'][sorted_indices, :, :]

        def replace_nan_or_none(value):
            if value is None or (isinstance(value, (float, int)) and np.isnan(value)):
                return 0
            return value

        results['FoundFrequencies'] = np.array(
            [[replace_nan_or_none(val) for val in row] for row in results['FoundFrequencies']])
        results['FoundDampings'] = np.array(
            [[replace_nan_or_none(val) for val in row] for row in results['FoundDampings']])

    # Time-domain features
    results['statistics']['timeDomain'] = {}
    # Root Mean Square
    results['statistics']['timeDomain']['rms'] = np.sqrt(np.mean(timedata ** 2, axis=0))
    # Standard deviation
    results['statistics']['timeDomain']['std'] = np.std(timedata, axis=0, ddof=1)
    # Skewness
    results['statistics']['timeDomain']['skw'] = scipy.stats.skew(timedata)
    # Kurtosis
    kurt = new_kurtosis(timedata)
    results['statistics']['timeDomain']['kurtosis'] = kurt

    return results


def new_kurtosis(x, flag=1, dim=None):
    if flag not in [0, 1]:
        raise ValueError("flag should be 0 or 1")

    if dim is None:
        if x.size == 0:
            return np.nan
        dim = next((i for i, size in enumerate(x.shape) if size != 1), 0)

    # Center X, compute its fourth and second moments, and compute the uncorrected kurtosis.
    x0 = x - np.nanmean(x, axis=dim)
    s2 = np.nanmean(x0**2, axis=dim)  # biased variance estimator
    m4 = np.nanmean(x0**4, axis=dim)
    k = m4 / s2**2

    # Bias correct the kurtosis.
    if flag == 0:
        n = np.sum(~np.isnan(x), axis=dim)
        n[n < 4] = np.nan  # bias correction is not defined for n < 4.
        k = ((n + 1) * k - 3 * (n - 1)) * (n - 1) / ((n - 2) * (n - 3)) + 3

    return k

