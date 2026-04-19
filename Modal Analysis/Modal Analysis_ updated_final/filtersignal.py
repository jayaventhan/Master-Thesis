from scipy.signal import butter, filtfilt

def filtersignal(data, freqband):
    data['data'] = bandpass(data['data'], freqband, data['decfreq'])
    return data

# Additional function to replicate the behaviour of filtersignal(Matlab)
def bandpass(data, freqband, decfreq):
    nyquist_freq = 0.5 * decfreq
    freq_band_norm = [freq / nyquist_freq for freq in freqband]
    b, a = butter(2, freq_band_norm, btype='band')
    filtered_data = filtfilt(b, a, data)
    return filtered_data