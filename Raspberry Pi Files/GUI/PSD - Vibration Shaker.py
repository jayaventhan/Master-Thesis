import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch, get_window
from scipy.io import loadmat

fs = 1000
g = 9.81

print("Loading ADXL356 calibration data...")

data1 = loadmat('Calib_data_sensor_1.mat', squeeze_me=True)
data2 = loadmat('Calib_data_sensor_2.mat', squeeze_me=True)

# All 4 frequencies for Low RMS (1st set) and High RMS (2nd set)

low_freq_signals1 = [data1['RMS1_15_92'], data1['RMS1_40'], data1['RMS1_80'], data1['RMS1_159_2']]
high_freq_signals1 = [data1['RMS2_15_92'], data1['RMS2_40'], data1['RMS2_80'],
                      data1['RMS2_159_2']]

low_freq_signals2 = [data2['RMS1_15_92'], data2['RMS1_40'], data2['RMS1_80'], data2['RMS1_159_2']]
high_freq_signals2 = [data2['RMS2_15_92'], data2['RMS2_40'], data2['RMS2_80'],
                      data2['RMS2_159_2']]

freq_labels = ['15.92 Hz', '40 Hz', '80 Hz', '159.2 Hz']
colors = ['blue', 'red', 'green', 'magenta']

# MATLAB pwelch
def matlab_pwelch(x, fs):
    N = len(x)
    nperseg = int(np.floor(N / 8.5))
    noverlap = nperseg // 2
    window = get_window('hamming', nperseg)

    f, pxx = welch(x, fs=fs, window=window, nperseg=nperseg,
                   noverlap=noverlap, detrend='constant', scaling='density')
    return f, 10 * np.log10(pxx + 1e-12)


print("Computing 4 overlaid PSDs...")

# Compute PSDs for all frequencies
psds_low1 = [matlab_pwelch(s, fs) for s in low_freq_signals1]
psds_high1 = [matlab_pwelch(s, fs) for s in high_freq_signals1]
psds_low2 = [matlab_pwelch(s, fs) for s in low_freq_signals2]
psds_high2 = [matlab_pwelch(s, fs) for s in high_freq_signals2]

# FIGURE 1: 4 overlaid PSDs (2x2 grid)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('ADXL356 Shaker Calibration PSD', fontsize=16)

# Top-left: Sensor 1 Low RMS (all 4 frequencies overlaid)
ax = axes[0, 0]
for i, (f, psd) in enumerate(psds_low1):
    ax.plot(f, psd, color=colors[i], linewidth=2, label=freq_labels[i])
ax.set_xlim(0, 200)
ax.set_ylim([-100, 0])
ax.set_title('Sensor 1 - RMS 1 (All Frequencies)')
ax.set_ylabel('PSD [dB/Hz]')
ax.legend()
ax.grid(True, alpha=0.3)

# Top-right: Sensor 1 High RMS (all 4 frequencies overlaid)
ax = axes[0, 1]
for i, (f, psd) in enumerate(psds_high1):
    ax.plot(f, psd, color=colors[i], linewidth=2, label=freq_labels[i])
ax.set_xlim(0, 200)
ax.set_ylim([-100, 0])
ax.set_title('Sensor 1 - RMS 2 (All Frequencies)')
ax.set_ylabel('PSD [dB/Hz]')
ax.legend()
ax.grid(True, alpha=0.3)

# Bottom-left: Sensor 2 Low RMS (all 4 frequencies overlaid)
ax = axes[1, 0]
for i, (f, psd) in enumerate(psds_low2):
    ax.plot(f, psd, color=colors[i], linewidth=2, label=freq_labels[i])
ax.set_xlim(0, 200)
ax.set_ylim([-100, 0])
ax.set_title('Sensor 2 - RMS 1 (All Frequencies)')
ax.set_xlabel('Frequency [Hz]')
ax.grid(True, alpha=0.3)
ax.legend()

# Bottom-right: Sensor 2 High RMS (all 4 frequencies overlaid)
ax = axes[1, 1]
for i, (f, psd) in enumerate(psds_high2):
    ax.plot(f, psd, color=colors[i], linewidth=2, label=freq_labels[i])
ax.set_xlim(0, 200)
ax.set_ylim([-100, 0])
ax.set_title('Sensor 2 - RMS 2 (All Frequencies)')
ax.set_xlabel('Frequency [Hz]')
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.show()

# RMS Summary
RMS_low1 = [np.sqrt(np.mean((s - 1) ** 2)) * g for s in low_freq_signals1]
RMS_high1 = [np.sqrt(np.mean((s - 1) ** 2)) * g for s in high_freq_signals1]
RMS_low2 = [np.sqrt(np.mean((s - 1) ** 2)) * g for s in low_freq_signals2]
RMS_high2 = [np.sqrt(np.mean((s - 1) ** 2)) * g for s in high_freq_signals2]

fig, ax = plt.subplots(1, 1, figsize=(12, 8))

x = np.arange(len(freq_labels))
width = 0.18  # Narrow for 4 bars per group

# 4 bars per frequency: S1_Low, S1_High, S2_Low, S2_High
ax.bar(x - 1.5*width, RMS_low1,  width, label='Sensor 1 - RMS 1',  color='skyblue', alpha=0.8)
ax.bar(x - 0.5*width, RMS_high1, width, label='Sensor 1 - RMS 2', color='lightblue', alpha=0.8)
ax.bar(x + 0.5*width, RMS_low2,  width, label='Sensor 2 - RMS 1',  color='lightcoral', alpha=0.8)
ax.bar(x + 1.5*width, RMS_high2, width, label='Sensor 2 - RMS 2', color='salmon', alpha=0.8)

ax.set_xlabel('Excitation Frequency [Hz]')
ax.set_ylabel('RMS Acceleration [m/s²]')
ax.set_title('RMS Comparison: Sensor 1 vs Sensor 2 - RMS Comparison')
ax.set_xticks(x)
ax.set_xticklabels(freq_labels)
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Add values on top of bars
for i in range(len(freq_labels)):
    ax.text(i - 1.5*width, RMS_low1[i] + 0.01,  f'{RMS_low1[i]:.3f}',  ha='center', va='bottom')
    ax.text(i - 0.5*width, RMS_high1[i] + 0.01, f'{RMS_high1[i]:.3f}', ha='center', va='bottom')
    ax.text(i + 0.5*width, RMS_low2[i] + 0.01,  f'{RMS_low2[i]:.3f}',  ha='center', va='bottom')
    ax.text(i + 1.5*width, RMS_high2[i] + 0.01, f'{RMS_high2[i]:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# Print table
print("\nRMS Table [m/s²]:")
print("Freq\tS1_Low\tS1_High\tS2_Low\tS2_High")
for i, f in enumerate(freq_labels):
    print(f"{f}\t{RMS_low1[i]:.3f}\t{RMS_high1[i]:.3f}\t{RMS_low2[i]:.3f}\t{RMS_high2[i]:.3f}")