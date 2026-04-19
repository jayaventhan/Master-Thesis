import numpy as np


def a_c_reduction(A_modal, C_modal, data, settings):
    # Estimate frequencies for cleaning
    f_Temp = np.diag(np.imag(A_modal)) / (2 * np.pi)

    # Criteria 1:
    f_Temp[f_Temp > (data['decfreq'] / 2 - 1)] = np.nan
    f_Temp[f_Temp < (-(data['decfreq'] / 2 - 1))] = np.nan

    # Criteria 2:
    f_Temp[np.abs(f_Temp) < (data['decfreq'] / (10 * settings['timeshifts']))] = np.nan

    # Criteria 3:
    ref = 0.0000001
    tol = abs(ref) * 0.001
    id_f = np.where(f_Temp > ref)[0]

    # Criteria 4:
    id_f_filtered = []
    for nn in id_f:
        conj_co = f_Temp[(np.abs(f_Temp) < f_Temp[nn] + tol) & (np.abs(f_Temp) > f_Temp[nn] - tol)]

        if len(conj_co) >= 2:
            id_f_filtered.append(nn)

    id_f = id_f_filtered

    # Final reduction of A
    # Estimate A_modal_red with row index
    A_modal_temp = np.diag(A_modal)
    A_modal_red = A_modal_temp[id_f]

    # Damping criteria
    D = -np.real(A_modal_red) / np.abs(A_modal_red)
    id_d = np.where((D > 0) & (D < 0.3))[0]
    D = D[id_d]

    # Reduced frequencies
    f_Temp = f_Temp[id_f]
    f = f_Temp[id_d]

    # Final reduction of C matrix
    C_modal = C_modal[:, id_f]
    CC_modal_shape = np.shape(C_modal)
    C_modal_red = C_modal[:, id_d]
    CC_modal_redshape = np.shape(C_modal_red)

    return f, D, C_modal_red
