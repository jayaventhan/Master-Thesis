import numpy as np
from multiprocessing import Pool


def mshm_ssi_cov_2_multi(data, settings, results, logs):
    H1 = results['H1']
    H0 = results['H0']

    num_sensors = data['data'].shape[1]
    max_order = settings['maxorder']

    fall_red = {}
    Dall_red = {}
    Mall_red = {}
    mtn_frequencies = {}
    mtn_dampings = {}
    mtn_modeshapes = {}
    mtn_values = {}

    def process_ord_no(ord_no):
        U_red, S_red, V_red = np.linalg.svd(H0[:ord_no, :ord_no])
        SS_red = np.sqrt(S_red)
        zH, sH = S_red.shape
        H1temp = H1[:zH, :sH]

        dt = 1 / data['decfreq']
        A_dis = np.linalg.pinv(SS_red) @ U_red.T @ H1temp @ V_red @ np.linalg.pinv(SS_red)
        Eigenvaluematrix, Modalmatrix = np.linalg.eig(A_dis)
        A_modal = np.diag(np.log(Eigenvaluematrix) / dt)

        U_red_rows, _ = U_red.shape
        channels = data['data'].shape[1]
        E1 = np.hstack((np.eye(channels), np.zeros((channels, U_red_rows - channels))))
        C_dis = E1 @ (U_red @ SS_red)
        C_modal = C_dis @ Modalmatrix

        from a_c_reduction import a_c_reduction
        f, D, C_modal_red = a_c_reduction(A_modal, C_modal, data, settings)
        fall_red[ord_no] = f
        Dall_red[ord_no] = D
        Mall_red[ord_no] = C_modal_red

        if settings['mtn']['use'] == "yes":
            from mtn import mtn
            mtn_f, mtn_d, mtn_C, MTN = mtn(results, settings, Eigenvaluematrix, Modalmatrix, SS_red, V_red, C_dis,
                                           C_modal_red, dt, f, D)
            mtn_frequencies[ord_no] = mtn_f
            mtn_dampings[ord_no] = mtn_d
            mtn_modeshapes[ord_no] = mtn_C
            mtn_values[ord_no] = MTN

    with Pool() as pool:
        pool.map(process_ord_no, range(1 + num_sensors, max_order + 1))

    results['fall_red'] = np.array(list(fall_red.values()))
    if settings['mtn']['use'] == "yes":
        results['mtn_frequency'] = np.array(list(mtn_frequencies.values()))
        results['mtn_values'] = np.array(list(mtn_values.values()))

    results['Dall_red'] = np.array(list(Dall_red.values()))
    if settings['mtn']['use'] == "yes":
        results['mtn_damping'] = np.array(list(mtn_dampings.values()))

    Mall_red_list = list(Mall_red.values())
    results['Mall_red'] = np.array(Mall_red_list)
    if settings['mtn']['use'] == "yes":
        mtn_modeshapes_list = list(mtn_modeshapes.values())
        results['mtn_modeshapes'] = np.array(mtn_modeshapes_list)

    return results, logs