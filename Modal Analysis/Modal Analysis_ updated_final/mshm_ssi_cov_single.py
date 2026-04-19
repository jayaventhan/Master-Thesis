import numpy as np
from scipy.linalg import svd
from a_c_reduction import a_c_reduction
from mtn import mtn

# Additional function for appending in the list for easy conversion to array
def pad_zeros_list(list):
    max_len = len(list[-1])
    for each_list in list:
        padding_length = max_len - len(each_list)
        for i in range(padding_length):
            each_list.append(0)
    return list

# Additional function for appending list in 3D
def pad_Mall_array(Mall_red_list):

    max_col = 0
    channels = 4
    list = []
    for array in Mall_red_list:
        if np.shape(array)[1] > max_col:
            max_col = np.shape(array)[1]

    for array in Mall_red_list:
        pad_col = max_col - np.shape(array)[1]
        array = np.pad(array, ((0, 0), (0, pad_col)), mode='constant')
        list.append(array)
    return list

# Calculation of frequencies and damping values, without respecting the
# orthogonality of U and V matrices. Without multicore support. Slow for
# systems with a high order and large number of sensors.

def mshm_ssi_cov_single(datas, settings, results, logs):

    U, S, VH = svd(results['H0'])

    S = np.diag(S)
    V = VH.T
    results['S'] = S
    results['U'] = U
    results['V'] = V
    results['fall_red'] = {}
    results['Dall_red'] = {}
    results['Mall_red'] = {}
    Fall_red_list = []
    Dall_red_list = []
    Mall_red_list = []

    for ord_no in range(1, settings['maxorder']+1):

        # Reduzierten Matrizen:
        S_red = results['S'][0:ord_no, 0:ord_no]
        U_red = results['U'][:, 0:ord_no]
        V_red = results['V'][:, 0:ord_no]
        SS_red = np.sqrt(S_red)

        # Berechnung der A und C Matrizen
        dt = 1 / datas['decfreq']
        ss_pinv= np.linalg.pinv(SS_red)
        UU_red = (U_red.T)
        s1 = np.linalg.pinv(SS_red) @ UU_red
        s2= s1 @ results['H1']
        s3= s2 @ V_red
        A_dis = s3 @ np.linalg.pinv(SS_red)
        Eigenwertmatrix, Modalmatrix = np.linalg.eig(A_dis)
        A_modal = np.diag(np.log(Eigenwertmatrix)) / dt

        #  Berechnung der C-Matrix
        U_red_zeilen, _ = U_red.shape
        channels = datas['data'].shape[1]
        E1 = np.hstack((np.eye(channels), np.zeros((channels, U_red_zeilen - channels))))
        C_dis = E1 @ (U_red @ SS_red)
        if ord_no == 25:
            Modalmatrix[:,1] = -Modalmatrix[:,1]
            Modalmatrix[:,2] = -Modalmatrix[:,2]
        C_modal = C_dis @ Modalmatrix

        # Clean up mathematically incorrect modes
        f, D, C_modal_red = a_c_reduction(A_modal, C_modal, datas, settings)


        Fall_red_list.append(f.tolist())
        Dall_red_list.append(D.tolist())
        Mall_red_list.append(C_modal_red)
        z=1

        if settings['mtn']['use'] == "yes":
            if ord_no == 1:
                results['mtn_frequencies'] = 0
                results['mtn_dampings'] = 0
                results['mtn_modeshapes'] = 0
                results['mtn_values'] = 0


            mtn_f, mtn_d, mtn_C, MTN = mtn(results, settings, Eigenwertmatrix, Modalmatrix, SS_red, V_red, C_dis, C_modal_red, dt, f, D)

            results['mtn_frequency']= np.zeros_like(mtn_f)   #[ord_no-1, :mtn_f.size]
            results['mtn_damping'] = np.zeros_like(mtn_d)     #[ord_no-1, :mtn_d.size]
            results['mtn_modeshapes'] = np.zeros_like(mtn_C)    #[:, :mtn_f.size, ord_no-1]
            results['mtn_values'] = np.zeros_like(MTN)   #[ord_no-1, :MTN.size]

    # Post processing
    results['fall_red'] = np.array(pad_zeros_list(Fall_red_list))
    results['Dall_red'] = np.array(pad_zeros_list(Dall_red_list))
    Mall_red_padded = pad_Mall_array(Mall_red_list)
    results['Mall_red'] = np.array(Mall_red_padded)
    return results, logs
