import numpy as np


def mshm_ssi_cov_2_single(data, settings, results, logs):
    _, j = data.data.shape

    for ord_no in range(1 + j, settings.maxorder + 1):
        U_red, S_red, V_red = np.linalg.svd(results.H0[:ord_no, :ord_no])
        SS_red = np.sqrt(S_red)

        dt = 1 / data.decfreq
        zH, sH = S_red.shape
        results.H1temp = results.H1[:zH, :sH]

        A_dis = np.linalg.pinv(SS_red) @ U_red.T @ results.H1temp @ V_red @ np.linalg.pinv(SS_red)

        Modalmatrix, Eigenwertmatrix = np.linalg.eig(A_dis)
        A_modal = np.log(np.diag(Eigenwertmatrix)) / dt
        A_modal = np.diag(A_modal)

        U_red_zeilen, _ = U_red.shape
        channels = data.data.shape[1]
        E1 = np.hstack((np.eye(channels), np.zeros((channels, U_red_zeilen - channels))))
        C_dis = E1 @ (U_red @ SS_red)
        C_modal = C_dis @ Modalmatrix

        from a_c_reduction import a_c_reduction
        f, D, C_modal_red = a_c_reduction(A_modal, C_modal, data, settings)
        results['fall_red'][ord_no - 1, :len(f)] = f
        results['Dall_red'][ord_no - 1, :len(D)] = D
        results['Mall_red'][:, :len(f), ord_no - 1] = C_modal_red

        if settings.mtn.use == "yes" and ord_no == 1:
            results['mtn_frequencies'] = np.zeros(0)
            results['mtn_dampings'] = np.zeros(0)
            results['mtn_modeshapes'] = np.zeros((0, channels))
            results['mtn_values'] = np.zeros(0)

        if settings.mtn.use == "yes":
            from mtn import mtn
            mtn_f, mtn_d, mtn_C, MTN = mtn(results, settings, Eigenwertmatrix, Modalmatrix, SS_red, V_red, C_dis,
                                           C_modal_red, dt, f, D)

            results['mtn_frequency'][ord_no - 1, :len(mtn_f)] = mtn_f
            results['mtn_damping'][ord_no - 1, :len(mtn_d)] = mtn_d
            results['mtn_modeshapes'][:, :len(mtn_f), ord_no - 1] = mtn_C
            results['mtn_values'][ord_no - 1, :len(MTN)] = MTN

    return results, logs
