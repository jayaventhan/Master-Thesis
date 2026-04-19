import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
# Sample rate and time values
fs = 1000  # Sampling frequency (Hz)
t = np.arange(0, 1, 1/fs)  # Time vector, 1 second of data

# Generate a sine wave signal
frequency = 5  # Frequency of the sine wave (Hz)
amplitude = 1.0
signal_data = amplitude * np.sin(2 * np.pi * frequency * t)
# Compute the Welch PSD
frequencies, psd = signal.welch(signal_data, fs=fs)
plt.figure(figsize=(8, 6))
plt.semilogy(frequencies, psd)
plt.title('Welch Power Spectral Density')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power/Frequency (dB/Hz)')
plt.grid()
plt.show()
