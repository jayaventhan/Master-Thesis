import numpy as np
import scipy.io as sio

# Load configuration file
def loadconfig_new(runs, input):

    # Settings for the current run
    settings = {
        'maxorder': None,
        'timeshifts': None
    }
    data = {}

    if not np.isnan(input.iloc[runs, 6]):
        settings['maxorder'] = input.iloc[runs, 6]
    if not np.isnan(input.iloc[runs, 7]):
        settings['timeshifts'] = input.iloc[runs, 7]


    try:
        settings['channel'] = int(input.iloc[runs, 4])
    except ValueError:
        settings['channel'] = input.iloc[runs, 4]

    settings['multicore'] = input.iloc[runs, 8]
    settings['channelname'] = input.iloc[runs, 5].split(' ')
    settings['freqband'] = input.iloc[runs, 9]
    settings['stab_save'] = input.iloc[runs, 22]
    settings['hankel_save'] = input.iloc[runs, 23]
    settings['pjname'] = input.iloc[runs, 0]
    settings['subname'] = input.iloc[runs, 1]

    settings['datapath'] = input.iloc[runs, 2]
    settings['structpath'] = input.iloc[runs, 3]
    settings['filename'] = settings['datapath'].split('\\')[-1]

    settings['redmethod'] = input.iloc[runs, 11]

    settings['clustering'] = {}
    settings['clustering']['method'] = input.iloc[runs, 18]

    if settings['clustering']['method'] == 'normal':
        settings['clustering']['dampTol'] = input.iloc[runs, 20]
        settings['clustering']['freqTol'] = input.iloc[runs, 19]
        settings['clustering']['kmFreq'] = np.nan
        settings['clustering']['kmDamp'] = np.nan
    elif settings['clustering']['method'] == 'kmeans':
        settings['clustering']['reuse'] = input.iloc[runs, 21]
        if settings['clustering']['reuse'] == 'yes':
            oldPJ = input.iloc[runs - 1, 0]
            oldSubname = input[runs - 1, 1]
            oldFilename = input[runs - 1, 2].split('\\')[-1]

            oldsettings = np.load(f'Ergebnisse/{oldPJ}/{oldSubname}/{oldFilename}/settings.npy',
                                  allow_pickle=True).item()
            settings['clustering']['kmFreq'] = oldsettings['clustering']['kmFreq']
            settings['clustering']['kmDamp'] = oldsettings['clustering']['kmDamp']
        settings['clustering']['freqTol'] = np.nan
        settings['clustering']['dampTol'] = np.nan

    settings['mtn'] = {}
    settings['mtn']['use'] = input.iloc[runs, 12]

    if settings['mtn']['use'].lower() == 'yes':
        settings['mtn']['threshold'] = input.iloc[runs, 13]
    else:
        settings['mtn']['threshold'] = np.nan

    # Load data struct for current run
    dat = sio.loadmat(input.iloc[runs, 2])
    data['data'] = dat[input.iloc[runs, 3]]
    data['fs'] = input.iloc[runs, 10]
    data['block'] = None

    settings['bandpass'] = {}
    settings['bandpass']['use'] = input.iloc[runs, 14]

    if settings['bandpass']['use'].lower() == 'yes':
        settings['bandpass']['filterband'] = float(input.iloc[runs, 15])
    else:
        settings['bandpass']['filterband'] = np.nan

    settings['submatrices'] = {}
    settings['submatrices']['use'] = input.iloc[runs, 16]

    if settings['submatrices']['use'].lower() == 'yes':
        settings['submatrices']['num'] = input.iloc[runs, 17]
    else:
        settings['submatrices']['num'] = np.nan

    return settings, data
