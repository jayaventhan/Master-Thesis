import numpy as np
import matplotlib.pyplot as plt


def mtn(results, settings, Eigenwertmatrix, Modalmatrix, SS_red, V_red, C_dis, C_modal_red, dt, f, D):
    if f is None:
        f = np.array([0])
        D = np.array([0])
        C_modal_red = np.zeros((C_dis.shape[0], 1))
        MTN = np.array([0])
    else:
        MTN = np.empty(0)

    # Equidistant frequency axis
    nfft = 1024 * 4
    omega = np.linspace(0, (1 / dt * 2 * np.pi), nfft)
    freq_ref = omega / (2 * np.pi)
    zz = np.exp(1j * omega * dt)  # z-Transformation

    # Controllability matrix
    Contr = np.dot(SS_red, V_red.T)
    Gref = Contr[:, :len(settings.channel)]  # First columns of controllability matrix
    Gm = np.linalg.inv(Modalmatrix).dot(Gref)
    C_modal = C_dis.dot(Modalmatrix)

    kk = 0
    for ii in range(0, len(np.diag(Eigenwertmatrix)), 2):
        kk += 1
        Syyi = np.empty((C_modal.shape[0], len(zz)), dtype=np.complex)

        for jj in range(len(zz)):
            # PSD of outputs to calculate MTN
            Syyi[:, jj] = np.diag(C_modal[:, ii] @ np.linalg.pinv(zz[jj] - Eigenwertmatrix[ii, ii]) @ Gm[ii, :]
                                  + results.H0[:len(settings.channel), :len(settings.channel)]
                                  + Gm[ii, :].T @ np.linalg.pinv(zz[jj] ** (-1) - Eigenwertmatrix[ii, ii]) @ C_modal[:, ii].T)

        plt.plot(freq_ref, 10 * np.log10(np.abs(Syyi)), 'k')
        plt.hold(True)

        # Modale Transfernorm
        maxMTN_index = np.argmax(np.max(np.abs(Syyi[:, :len(zz) // 2]), axis=0))
        modal_transfer_norm = np.max(np.abs(Syyi[:, :len(zz) // 2]), axis=0)[maxMTN_index]
        # Starrmoden und Moden oberhalb Nyquist-Frequenz entfernen
        frequencies = freq_ref[maxMTN_index]
        if frequencies <= 1e-5 or frequencies >= (freq_ref[len(freq_ref) // 2] - 1e-5):
            modal_transfer_norm = 0

        MTN = np.append(MTN, modal_transfer_norm)

    plt.close('all')

    # Selection of frequencies with highest MTN:
    mtnToKeep = settings['mtn']['threshold']
    if 0 < mtnToKeep < 1:
        # Number of MTN values to keep
        NumOfMTN = len(MTN)
        NumOfMtnToUse = int(np.ceil(NumOfMTN * mtnToKeep))
        sortedMTN = np.sort(MTN)[::-1]
        largestMTN = sortedMTN[:NumOfMtnToUse]  # Nehme die größten Transfernormen
        thresholdMTN = np.min(largestMTN)  # Minimaler Wert daraus ist Grenzwert

        # Take all MTN larger than threshold value
        idx_mtn = np.where(MTN >= thresholdMTN)[0]

    elif mtnToKeep == 1:
        idx_mtn = np.where(MTN >= np.mean(MTN))[0]

    mtn_frequencies = freq_ref[maxMTN_index][idx_mtn]  # Frequenzen der größten Transfernormen
    MTN = MTN[idx_mtn]

    originalFrequencyIndices = []
    for freq in mtn_frequencies:
        # Ordne die gefundenen Frequenzen den zugehörigen, tatsächlichen Polen zu
        originalFrequencyIndices.append(np.argmin(np.abs(freq - f)))
    originalFrequencyIndices = np.unique(originalFrequencyIndices)
    MTN = MTN[originalFrequencyIndices]

    try:
        C_modal_red = C_modal_red[:, originalFrequencyIndices]
        f = f[originalFrequencyIndices]
        D = D[originalFrequencyIndices]

        if f.shape[1] > f.shape[0]:
            f = f.T
            D = D.T
            # MTN = MTN.T
    except:
        C_modal_red = np.zeros((D.shape[0], 1))
        f = np.array([0])
        D = np.array([0])
        MTN = np.array([0])

    return f, D, C_modal_red, MTN
