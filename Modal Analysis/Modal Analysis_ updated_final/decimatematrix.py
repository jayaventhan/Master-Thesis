import numpy as np
from new_decimate import new_decimate

def decimatematrix(data, decfak, fs):

    # Dezimiert die gegebene Matrix (data) um den decimierungsfaktor (decfak)
    # datadec enthält die dezimierten Daten, decfreq die neue Frequenz
    # [datadec, decfreq] = decimatematrix(data, decfak, fs)

    i, j = data.shape
    if j > i:
        data = data.T

    # Preallocation
    ii, jj = data.shape
    datadec = np.zeros((np.ceil(ii / decfak).astype(int), jj))

    data = np.array(data, dtype=np.float64)
    precision = 4
    data = np.around(data, decimals=precision)

    # for loop to decimate matrix
    for nn in range(jj):

        datadec[:, nn] = new_decimate(data[:, nn], decfak)

    decfreq = fs / decfak

    return datadec, decfreq
