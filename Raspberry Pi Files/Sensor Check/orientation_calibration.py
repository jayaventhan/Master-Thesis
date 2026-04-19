import time
import numpy as np
from daqhats import mcc128, AnalogInputMode, AnalogInputRange

# ======================================================
# CHANNEL MAP (CHANGE IF YOUR WIRING IS DIFFERENT)
# ======================================================

CH_X1 = 0   # Sensor 1 X
CH_Y1 = 1   # Sensor 1 Y
CH_X2 = 2   # Sensor 2 X
CH_Y2 = 3   # Sensor 2 Y

address = 0



# ======================================================
# MCC128 INIT
# ======================================================

hat = mcc128(address)
hat.a_in_mode_write(AnalogInputMode.SE)
hat.a_in_range_write(AnalogInputRange.BIP_10V)

print("\nMCC128 ready — Guided Calibration\n")

# ======================================================
# HELPER FUNCTION
# ======================================================

def measure_average(seconds=3):

    samples = []

    print("  measuring... keep sensor still")

    start = time.time()
    while time.time() - start < seconds:

        v0 = hat.a_in_read(CH_X1)
        v1 = hat.a_in_read(CH_Y1)
        v2 = hat.a_in_read(CH_X2)
        v3 = hat.a_in_read(CH_Y2)

        samples.append([v0, v1, v2, v3])
        time.sleep(0.01)

    return np.mean(samples, axis=0)

# ======================================================
# CALIBRATION STEPS
# ======================================================

print("Follow the instructions carefully.\n")

input("Place BOTH sensors so +X points UP. Press ENTER...")
X_up = measure_average()

input("\nFlip BOTH sensors so +X points DOWN. Press ENTER...")
X_down = measure_average()

input("\nRotate BOTH sensors so "
      "+Y points UP. Press ENTER...")
Y_up = measure_average()

input("\nFlip BOTH sensors so +Y points DOWN. Press ENTER...")
Y_down = measure_average()

# ======================================================
# CALCULATE BIAS & SCALE
# ======================================================

def calc_bias_scale(up, down):
    bias = (up + down) / 2.0
    scale = (up - down) / 2.0
    return bias, scale

bias_x1, scale_x1 = calc_bias_scale(X_up[0], X_down[0])
bias_y1, scale_y1 = calc_bias_scale(Y_up[1], Y_down[1])

bias_x2, scale_x2 = calc_bias_scale(X_up[2], X_down[2])
bias_y2, scale_y2 = calc_bias_scale(Y_up[3], Y_down[3])

# ======================================================
# PRINT RESULTS
# ======================================================

print("\n=========== CALIBRATION RESULTS ===========")

print("\nSensor 1:")
print(f"  BIAS_X1  = {bias_x1:.6f}")
print(f"  SCALE_X1 = {scale_x1:.6f}  (volts per g)")
print(f"  BIAS_Y1  = {bias_y1:.6f}")
print(f"  SCALE_Y1 = {scale_y1:.6f}")

print("\nSensor 2:")
print(f"  BIAS_X2  = {bias_x2:.6f}")
print(f"  SCALE_X2 = {scale_x2:.6f}")
print(f"  BIAS_Y2  = {bias_y2:.6f}")
print(f"  SCALE_Y2 = {scale_y2:.6f}")

print("\nCopy these values into your live graph program.")
print("============================================\n")

