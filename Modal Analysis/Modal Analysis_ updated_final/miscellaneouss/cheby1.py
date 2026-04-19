import numpy as np
import scipy.io as sio
from scipy import signal
import matplotlib.pyplot as plt

# Load data from MATLAB
mat_data = sio.loadmat('sample_data.mat')
x = mat_data['x'].flatten()
fs = mat_data['fs'][0][0]


# Compute Welch PSD estimate

f_python, pxx_python = signal.welch(x, fs, window='hamming',nfft=len(x))

# Plot results
plt.figure()
plt.plot(f_python, 10*np.log10(pxx_python))
plt.xlabel('Frequency (Hz)')
plt.ylabel('PSD (dB/Hz)')
plt.title('Python Welch PSD Estimate')
plt.show()