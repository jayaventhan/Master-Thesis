import numpy as np

# Prepare data for calculation
def data_preprocessing(data, settings):

    # Change dimensions of vector in case of wrong alignment
    row, col = data['data'].shape
    if col > row:
        data['data'] = data['data'].T
    _, col = data['data'].shape

    # Channel and Block selection
    # Convert settings['channel'] to a list of integers if it's a string
    if isinstance(settings['channel'], str):
        settings['channel'] = [int(ch) for ch in settings['channel'].split()]
    elif isinstance(settings['channel'], (int, np.integer)):
        settings['channel'] = [settings['channel']]

    # Take the maximum value from the channel list
    max_channel = max(settings['channel'])

    # Check if data['block'] is empty
    if 'block' not in data or not data['block']:
        # Select all rows and columns up to the maximum channel
        data['data'] = data['data'][:, :max_channel]
    else:
        # Ensure data['block'] is a list of integers
        if isinstance(data['block'], (int, np.integer)):
            data['block'] = [data['block']]

        # Select rows specified in data['block'] and columns up to the maximum channel
        data['data'] = data['data'][data['block'], :max_channel]

    # Reduzierung std bezogen auf das erste Signal
    # data['data'] = (data['data'] - np.ones(data['data'].shape) * np.diag(np.mean(data['data'], axis=0))) / np.std(data['data'][:, 0])
    # not active, impact must be analyzed.

    # Estimation of decimate factor, according to the selected frequency band
    # if no freqband is selected or data.fs is smaller than settings.freqband*2
    # settings.freqband will be set to fs/2

    if data['fs'] <= settings['freqband'] * 2:
        settings['freqband'] = data['fs'] / 2
        data['decfreq'] = data['fs']
    elif data['fs'] > settings['freqband'] * 2:
        data['decfac'] = round(data['fs'] / (settings['freqband'] * 2))
        from decimatematrix import decimatematrix
        data['data'], data['decfreq'] = decimatematrix(data['data'], data['decfac'], data['fs'])

    if settings['freqband'] is None:
        settings['freqband'] = data['fs'] / 2
        data['decfreq'] = data['fs']

    return settings, data


