import numpy as np
from scipy.signal import firwin, filtfilt, cheby1
from scipy.sparse import issparse


def filtmag_db(b, a, f):
    top = np.exp(-1j * np.arange(len(b)) * np.pi * f) @ b
    bot = np.exp(-1j * np.arange(len(a)) * np.pi * f) @ a

    h = 20 * np.log10(np.abs(top / bot))
    return h

def validate_input(x, r):
    if x.size == 0 or issparse(x) or x.dtype != np.float64:
        raise ValueError('Invalid input X')

    if abs(r - np.fix(r)) > np.finfo(float).eps or r <= 0:
        raise ValueError('Invalid decimation factor R')

def new_decimate(idata, r, option='iir'):
    validate_input(idata, r)

    if np.fix(r) == 1:
        odata = idata.copy()
        return odata

    if option == 'fir':
        nfilt = 8
    elif option == 'iir':
        nfilt = 8
    else:
        raise ValueError('Invalid option')

    nd = len(idata)
    m = idata.shape[0]
    nout = int(np.ceil(nd / r))

    if option == 'fir':
        b = firwin(nfilt, 1/r)
        nfilt = nfilt + 1
        itemp = 2 * idata[0] - idata[(nfilt+1):1:-1]
        itemp, zi = filtfilt(b, [1], itemp)
        odata, zf = filtfilt(b, [1], idata, zi)
        if m == 1:
            itemp = np.zeros(2 * nfilt)
        else:
            itemp = np.zeros((2 * nfilt, 1))
        itemp[:] = 2 * idata[-1] - idata[(nd-1):-1:(nd-2*nfilt)]
        itemp = filtfilt(b, [1], itemp, zf)
        gd = np.round(filtmag_db(b, [1], 0.8/r)[0]) + 1
        list_ = np.arange(gd, nd, step=r, dtype=int)
        odata = odata[list_]
        lod = len(odata)
        nlen = nout - lod
        nbeg = r - (nd - list_[-1])
        if m == 1:
            odata = np.concatenate((odata, itemp[nbeg:r:(nbeg + nlen*r)]))
        else:
            odata = np.concatenate((odata, itemp[nbeg:r:(nbeg + nlen*r)]))

    else:  # option == 'iir'
        rip = 0.05  # passband ripple in dB
        nfilt = 8  # Initial filter order, you can adjust this value
        b, a = cheby1(nfilt, rip, 0.8 / r)

        while np.all(b == 0) or (np.abs(filtmag_db(b, a, 0.8 / r) + rip) > 1e-6):
            nfilt -= 1
            if nfilt == 0:
                break
            b, a = cheby1(nfilt, rip, 0.8 / r)

        if nfilt == 0:
            raise ValueError('Invalid Range')

        # Pad-length should be multiplied by 3 to get similar results which we get in Matlab
        odata = filtfilt(b, a, idata,axis=0,padtype='odd', padlen=3*(max(len(b), len(a))-1))
        nbeg = r - (r * nout - nd)
        odata = odata[nbeg-1:nd:r]

    return odata






