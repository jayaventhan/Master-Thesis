import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from daqhats import mcc128, OptionFlags

# ================= USER CONFIG =================
FS = 200
SAMPLES_PER_READ = 200
RUN_TIME_SECONDS = 120

CHANNELS = [0, 1, 2, 3]
LABELS = ["S1_X", "S1_Y", "S2_X", "S2_Y"]
NCH = len(CHANNELS)

# ================= SENSOR CALIBRATION =================
# >>> YOUR REAL CALIBRATED VALUES <<<

BIAS = [
    0.894728,   # S1_X
    0.896215,   # S1_Y
    0.907196,   # S2_X
    0.915284    # S2_Y
]

SCALE = [
    0.076501,   # S1_X
    0.075812,   # S1_Y
    0.080153,   # S2_X
    0.079945    # S2_Y
]

# ================= PLOT Y-LIMITS =================
VOLTAGE_Y_MIN = -1.5
VOLTAGE_Y_MAX = 1.5

SENS_Y_MIN = -1.5
SENS_Y_MAX = 1.5

OUTPUT_FILE = "condition_monitoring_10min.xlsx"

# ================= TIMESTAMP =================
experiment_start = datetime.now()

# ================= MCC128 INIT =================
board = mcc128(0)

channel_mask = 0
for ch in CHANNELS:
    channel_mask |= (1 << ch)

board.a_in_scan_start(
    channel_mask,
    0,
    FS,
    OptionFlags.CONTINUOUS
)

print("\nAcquisition started")
print(f"Start time: {experiment_start.strftime('%Y-%m-%d %H:%M:%S')}")
print("------------------------------------------------------------\n")

# ================= DATA STORAGE =================
time_axis = []
timestamp_axis = []

mean_v_hist = {label: [] for label in LABELS}
mean_g_hist = {label: [] for label in LABELS}

raw_time = []
raw_voltage = {label: [] for label in LABELS}

# ================= LIVE PLOTS =================
plt.ion()

# ---- Live Voltage Plot ----
fig_v, ax_v = plt.subplots(figsize=(10, 5))
lines_v = []
for label in LABELS:
    line, = ax_v.plot([], [], lw=1, label=label)
    lines_v.append(line)

ax_v.set_xlabel("Time (s)")
ax_v.set_ylabel("Voltage (V)")
ax_v.set_title("Live Raw Voltage (All Channels)")
ax_v.set_ylim(VOLTAGE_Y_MIN, VOLTAGE_Y_MAX)
ax_v.grid(True)
ax_v.legend()

# ---- Live Acceleration Plot ----
fig_g, ax_g = plt.subplots(figsize=(10, 5))
lines_g = []
for label in LABELS:
    line, = ax_g.plot([], [], lw=1, label=label)
    lines_g.append(line)

ax_g.set_xlabel("Time (s)")
ax_g.set_ylabel("Acceleration (g)")
ax_g.set_title("Live Calibrated Acceleration (All Channels)")
ax_g.set_ylim(SENS_Y_MIN, SENS_Y_MAX)
ax_g.grid(True)
ax_g.legend()

# ================= ACQUISITION LOOP =================
sec = 0

try:
    while sec < RUN_TIME_SECONDS:

        scan = board.a_in_scan_read(SAMPLES_PER_READ, 2.0)
        if not scan.data:
            continue

        data = np.asarray(scan.data)

        # De-interleave channels
        v_ch = [data[i::NCH] for i in range(NCH)]

        # ===== CALIBRATED CONVERSION =====
        g_ch = [(v_ch[i] - BIAS[i]) / SCALE[i] for i in range(NCH)]

        t = np.linspace(sec, sec + 1, SAMPLES_PER_READ, endpoint=False)

        # ---- Console Output ----
        print(f"t = {sec+1:4d} s | ", end="")
        for i, label in enumerate(LABELS):
            mv = np.mean(v_ch[i])
            mg = np.mean(g_ch[i])
            mean_v_hist[label].append(mv)
            mean_g_hist[label].append(mg)
            print(f"{label}: {mv:+.4f} V | {mg:+.3f} g   ", end="")
        print()

        time_axis.append(sec + 1)
        timestamp_axis.append(datetime.now())

        raw_time.extend(t)
        for i, label in enumerate(LABELS):
            raw_voltage[label].extend(v_ch[i])

        # ---- Update Live Voltage Plot ----
        for i in range(NCH):
            lines_v[i].set_data(t, v_ch[i])
        ax_v.set_xlim(sec, sec + 1)

        # ---- Update Live Acceleration Plot ----
        for i in range(NCH):
            lines_g[i].set_data(t, g_ch[i])
        ax_g.set_xlim(sec, sec + 1)

        plt.pause(0.01)
        sec += 1

except KeyboardInterrupt:
    print("\nAcquisition interrupted by user.")

# ================= CLEANUP =================
board.a_in_scan_stop()
board.a_in_scan_cleanup()
plt.ioff()

print("\nAcquisition finished")
print("------------------------------------------------------------")

# ================= FINAL RAW VOLTAGE =================
plt.figure(figsize=(12, 5))
for label in LABELS:
    plt.plot(raw_time, raw_voltage[label], label=label)

plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("Raw Voltage vs Time")
plt.ylim(VOLTAGE_Y_MIN, VOLTAGE_Y_MAX)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ================= FINAL MEAN ACCELERATION =================
plt.figure(figsize=(10, 5))
for label in LABELS:
    plt.plot(time_axis, mean_g_hist[label], label=label)

plt.xlabel("Time (s)")
plt.ylabel("Mean Acceleration (g)")
plt.title("Mean Calibrated Acceleration vs Time")
plt.ylim(SENS_Y_MIN, SENS_Y_MAX)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ================= EXCEL EXPORT =================
print(f"\nExporting data to Excel: {OUTPUT_FILE}")

config_df = pd.DataFrame({
    "Parameter": [
        "Experiment Start Date",
        "Experiment Start Time",
        "Sampling Frequency (Hz)",
        "Samples per Read",
        "Run Time (s)",
        "Channels",
        "Labels"
    ],
    "Value": [
        experiment_start.strftime("%Y-%m-%d"),
        experiment_start.strftime("%H:%M:%S"),
        FS,
        SAMPLES_PER_READ,
        RUN_TIME_SECONDS,
        str(CHANNELS),
        str(LABELS)
    ]
})

mean_g_df = pd.DataFrame(mean_g_hist)
mean_g_df.insert(0, "Time (s)", time_axis)
mean_g_df.insert(1, "Timestamp", timestamp_axis)

with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    config_df.to_excel(writer, sheet_name="Config", index=False)
    mean_g_df.to_excel(writer, sheet_name="Mean_Acceleration", index=False)

print("Excel export completed successfully!")
