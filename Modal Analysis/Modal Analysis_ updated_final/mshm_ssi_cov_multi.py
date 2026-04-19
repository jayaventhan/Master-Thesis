import numpy as np
from scipy.linalg import pinv
from scipy.linalg import eig

#Method 1 - without multicore support.

# Calculation of frequencies and damping values, without respecting the
# orthogonality of U and V matrices. With multicore support. Faster for
# systems with a high order and large number of sensors. Best to use for continuous calculations
def mshm_ssi_cov_multi(data, settings, results, logs):

    results['U'], results['S'], results['V'] = np.linalg.svd(results['H0'])
    H1 = results['H1']
    fall_red = {}
    Dall_red = {}
    Mall_red = {}
    mtn_frequency = {}
    mtn_damping = {}
    mtn_modeshapes = {}
    mtn_values = {}

    for ord_no in range(1, settings.maxorder + 1):

        # Reduzierten Matrizen:
        S_red = results['S'][:ord_no, :ord_no]
        U_red = results['U'][:, :ord_no]
        V_red = results['V'][:, :ord_no]
        SS_red = np.sqrt(S_red)

        # Berechnung der A und G Matrizen
        dt = 1 / data['decfreq']
        A_dis = pinv(SS_red) @ U_red['T'] @ H1 @ V_red @ pinv(SS_red)

        Modalmatrix, Eigenwertmatrix = eig(A_dis)
        A_modal = np.log(np.diag(Eigenwertmatrix)) / dt
        A_modal = np.diag(A_modal)

        # Berechnung der C-Matrix
        U_red_zeilen, _ = U_red.shape
        _, channels = data['data'].shape
        E1 = np.hstack((np.eye(channels), np.zeros((channels, U_red_zeilen - channels))))
        C_dis = E1 @ (U_red @ SS_red)
        C_modal = C_dis @ Modalmatrix

        from a_c_reduction import a_c_reduction
        f, D, C_modal_red = a_c_reduction(A_modal, C_modal, data, settings)
        results['fall_red'][ord_no - 1, :len(f)] = f
        results['Dall_red'][ord_no - 1, :len(D)] = D
        results['Mall_red'][..., ord_no - 1, :C_modal_red.shape[1]] = C_modal_red

        if settings.mtn.use == "yes":
            from mtn import mtn
            mtn_f, mtn_d, mtn_C, MTN = mtn(results, settings, Eigenwertmatrix, Modalmatrix, SS_red, V_red, C_dis, C_modal_red, dt, f, D)
            results[mtn_frequency][ord_no - 1, :len(mtn_f)] = mtn_f
            results[mtn_damping][ord_no - 1, :len(mtn_d)] = mtn_d
            results[mtn_modeshapes][..., ord_no - 1, :C_modal_red.shape[1]] = mtn_C
            results[mtn_values][ord_no - 1, :len(MTN)] = MTN

    return results, logs

