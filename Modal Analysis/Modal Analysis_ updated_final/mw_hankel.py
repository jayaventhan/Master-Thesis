import numpy as np

def mw_hankel(data, timeshifts):
    data = data.T  # Transpose the data matrix
    ch, nt = data.shape

    # Setting timeshifts to alpha and beta According to mathematical notation
    alpha = timeshifts
    beta = timeshifts
    hankeltmp = np.zeros((ch * (alpha + 1 + beta), ch))
    hankel = np.zeros((ch * (alpha + 1), ch * (beta + 1)))

    # Pre-allocation of empty Hankelmatrix which includes Timeshift 0, to be able to get H0 and H1,
    # according to definition the size is estimated by channel*(alpha+1) / channel*(beta+1).
    # Alpha is equal to beta. Different variable names are used so that the program is similar to the
    # definition in theory. Remember we start at zero timelag

    # Fill column based matrix hankeltmp, which contains all necessary timesteps from 0 to alpha/beta+1.
    for ii in range(1, alpha + beta + 2):
        hankeltmp[ch * (ii - 1):ii * ch, :ch] = (1 / (nt - ii + 1)) * np.dot(data[:, :nt - ii + 1], data[:, ii - 1:nt].T)

    # Change the row matrix into a square matrix according to the definition of a hankel matrix
    for nn in range(beta + 1):
        hankel[:ch * (alpha + 1), ch * nn:ch * nn + ch] = hankeltmp[nn * ch:ch * (alpha + 1) + nn * ch, :ch]

    # Get H0 and H1 out of hankel
    H0 = hankel[ch * 0:(alpha + 0) * ch, ch:ch * (beta + 1)]
    H1 = hankel[ch * 1:(alpha + 1) * ch, ch:ch * (beta + 1)]

    return H0, H1
