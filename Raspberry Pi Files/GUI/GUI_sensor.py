import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import pandas as pd

import os
import subprocess

import scipy.io as sio
from openpyxl import load_workbook

import json
from datetime import datetime

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from daqhats import mcc128, OptionFlags

# Constants
MAX_CHANNELS = 6

DEFAULT_NAMES = [
    "Sensor1_X", "Sensor1_Y",
    "Sensor2_X", "Sensor2_Y",
    "Sensor3_X", "Sensor3_Y"
]

DEFAULT_FS = 200
SENSITIVITY = 0.08      # V/g (ADXL)
PLOT_WINDOW_S = 5.0     # seconds shown in live plot
Y_MIN_G = 0.02    # minimum visible g range
Y_MIN_V = 0.2     # minimum visible voltage range
LIVE_PLOT_SAMPLES = 500     # rolling samples shown
LIVE_PLOT_INTERVAL_MS = 30 # ~33 FPS
MAX_BUFFER_SAMPLES = 15000   # ~25 s @ 200 Hz
LIVE_WINDOW_S = 1.0
PLOT_INTERVAL_MS = 20

# GUI

class MCC128_GUI(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Data Acquisition & Modal Analysis")
        self.geometry("1100x650")
        # MCC128
        self.board = mcc128(0)
        self.running = False

       # Start time
        self.start_time = None

        # Channel variables
        self.var_enable = []
        self.var_name = []

        # Acquisition settings
        self.var_sample_rate = tk.StringVar(value="200")
        self.var_run_time = tk.StringVar(value="120")
        self.var_gain = tk.StringVar(value="1.0")
        self.var_sensitivity = tk.StringVar(value="0.08")
        self.var_unit = tk.StringVar(value="g")

        # Filter settings
        self.var_filter_type = tk.StringVar(value="None")
        self.var_fc_low = tk.StringVar(value="5")
        self.var_fc_high = tk.StringVar(value="100")
        self.var_filter_order = tk.StringVar(value="4")
        self.var_ma_window = tk.StringVar(value="5")

        self.var_status = tk.StringVar(value="Idle")
        self.channel_offset = [0.0] * MAX_CHANNELS

        self.sample_index = 0

        # ----- Modal analysis state -----
        self.modal_capture_start = None

        self.var_modal_mode = tk.StringVar(value="Manual")  # Manual | Timed
        self.var_modal_duration = tk.StringVar(value="20")  # seconds
        self.var_modal_script = tk.StringVar()
        self.var_modal_start_time = tk.StringVar(value="0")  # seconds after scan start
        self.modal_config_path = None
        self.scan_saved = False

        self.running = False
        self.start_time = None
        self.time_buf = []
        self.data_buf = [[] for _ in range(MAX_CHANNELS)]
        self.buffer_lock = threading.Lock()
        # ---- FULL scan buffers (never trimmed) ----
        self.time_buf_full = []
        self.data_buf_full = [[] for _ in range(MAX_CHANNELS)]
        self.modal_capture_end = None

        self.var_export = tk.BooleanVar(value=False)
        self.modal_script_path = (
            '/home/pijv/Condition Monitoring/Modal Analysis/modal analysis_mshm_pyth_based/start_ssi_cov.py'
        )

        self.modal_config_path = (
            '/home/pijv/Condition Monitoring/Modal Analysis/modal analysis_mshm_pyth_based/ma_start_neu_gui.xlsx'
        )

        # PSD
        self.var_enable_psd = tk.BooleanVar(value=False)


        self._build_gui()
        self._build_live_tab()
        self.after(PLOT_INTERVAL_MS, self.update_live_plot)

        # ===== CALIBRATION VALUES =====
        self.bias = [0.0] * MAX_CHANNELS
        self.scale = [0.08] * MAX_CHANNELS  # default sensitivity
        self.load_calibration()
        self.update_calibration_display()

    # GUI Layout

    def _build_gui(self):
        top = ttk.Frame(self)
        top.pack(fill="x", padx=10, pady=6)

        # ================= ACQUISITION SETTINGS =================
        settings = ttk.LabelFrame(top, text="Acquisition Settings")
        settings.pack(side="left", fill="x", expand=True)

        ttk.Label(settings, text="Sample Rate (Hz)").grid(row=0, column=0)
        ttk.Entry(settings, textvariable=self.var_sample_rate, width=8).grid(row=0, column=1)

        ttk.Label(settings, text="Run Time (s)").grid(row=0, column=2)
        ttk.Entry(settings, textvariable=self.var_run_time, width=8).grid(row=0, column=3)

        ttk.Label(settings, text="Gain").grid(row=0, column=4)
        ttk.Entry(settings, textvariable=self.var_gain, width=6).grid(row=0, column=5)

        ttk.Label(settings, text="Sensitivity (V/g)").grid(row=0, column=6)
        ttk.Entry(settings, textvariable=self.var_sensitivity, width=6).grid(row=0, column=7)

        ttk.Label(settings, text="Output Unit").grid(row=1, column=0)
        ttk.Radiobutton(settings, text="g", variable=self.var_unit, value="g").grid(row=1, column=1)
        ttk.Radiobutton(settings, text="V", variable=self.var_unit, value="V").grid(row=1, column=2)
        self.var_unit.trace_add("write", lambda *_: self.update_y_axis_label())

        # ================= FILTER SETTINGS (RIGHT) =================
        filt = ttk.LabelFrame(top, text="Filter Settings")
        filt.pack(side="right", fill="x", expand=True, padx=(8, 0))

        ttk.Label(filt, text="Type").grid(row=0, column=0, padx=4)
        ttk.Combobox(
            filt,
            textvariable=self.var_filter_type,
            values=["None", "Moving Average", "High-pass", "Low-pass", "Band-pass"],
            state="readonly",
            width=14
        ).grid(row=0, column=1)

        ttk.Label(filt, text="Cutoff Low (Hz)").grid(row=0, column=2, padx=4)
        ttk.Entry(filt, textvariable=self.var_fc_low, width=6).grid(row=0, column=3)

        ttk.Label(filt, text="Cutoff High (Hz)").grid(row=0, column=4, padx=4)
        ttk.Entry(filt, textvariable=self.var_fc_high, width=6).grid(row=0, column=5)

        ttk.Label(filt, text="Order").grid(row=0, column=6, padx=4)
        ttk.Entry(filt, textvariable=self.var_filter_order, width=4).grid(row=0, column=7)

        ttk.Label(filt, text="MA Window").grid(row=0, column=8, padx=4)
        ttk.Entry(filt, textvariable=self.var_ma_window, width=4).grid(row=0, column=9)

        # ================= SECOND ROW (4 SECTIONS) =================
        row2 = ttk.Frame(self)
        row2.pack(fill="x", padx=10, pady=10)
        row2.rowconfigure(0, weight=1)


        row2.columnconfigure(0, weight=1)
        row2.columnconfigure(1, weight=1)
        row2.columnconfigure(2, weight=1)
        row2.columnconfigure(3, weight=1)

        # ===================== Control Section ========================
        ctrlfrm = ttk.LabelFrame(row2, text="Control")
        ctrlfrm.grid(row=0, column=0, sticky="nsew", padx=5)

        ttk.Button(ctrlfrm, text="Start Scan", command=self.start_scan).pack(fill="x", padx=6, pady=3)
        ttk.Button(ctrlfrm, text="Stop Scan", command=self.stop_scan).pack(fill="x", padx=6, pady=3)
        ttk.Checkbutton(ctrlfrm, text="Export scanned data", variable=self.var_export).pack(anchor="w", padx=6)
        ttk.Checkbutton(ctrlfrm, text="Enable PSD", variable=self.var_enable_psd, command=self.toggle_psd).pack(anchor="w", padx=6, pady=(6, 2))
        ttk.Button(ctrlfrm, text="PSD (Last 1 sec)", command=self.compute_psd_last1).pack(fill="x", padx=6, pady=2)
        ttk.Label(ctrlfrm, textvariable=self.var_status).pack(anchor="w", padx=6, pady=4)

        # ===================Calibration Section ========================
        calfrm = ttk.LabelFrame(row2, text="Calibration of Sensors")
        calfrm.grid(row=0, column=1, sticky="nsew", padx=5)

        self.calib_info = tk.StringVar(value="No calibration yet")

        ttk.Label(calfrm, text="Last Calibration").pack(anchor="w", padx=6)

        ttk.Label(
            calfrm,
            textvariable=self.calib_info,
            justify="left"
        ).pack(anchor="w", padx=6)

        ttk.Button(
            calfrm,
            text="Start Calibration",
            command=self.start_calibration
        ).pack(fill="x", padx=6, pady=4)

        ttk.Button(
            calfrm,
            text="View Calibration History",
            command=self.show_calibration_history
        ).pack(fill="x", padx=6)

        # ================= CHANNELS Section =================
        chfrm = ttk.LabelFrame(row2, text="Channels")
        chfrm.grid(row=0, column=2, sticky="nsew", padx=5)
        for i in range(6):
            chfrm.columnconfigure(i, weight=1)

        for sensor in range(3):  # 3 sensors
            for axis in range(2):  # X and Y
                ch = sensor * 2 + axis

                v_en = tk.BooleanVar(value=True)
                v_nm = tk.StringVar(value=DEFAULT_NAMES[ch])

                col_offset = axis * 3

                ttk.Checkbutton(
                    chfrm,
                    text=f"Channel {ch + 1}",
                    variable=v_en
                ).grid(row=sensor, column=col_offset, sticky="w", padx=2, pady=3)

                ttk.Entry(
                    chfrm,
                    textvariable=v_nm,
                    width=14
                ).grid(row=sensor, column=col_offset + 1, sticky="w", padx=2)

                self.var_enable.append(v_en)
                self.var_name.append(v_nm)

                v_nm.trace_add("write", lambda *_: self.update_legend())

        # ==================== Modal Section ====================
        modalfrm = ttk.LabelFrame(row2, text="Modal Analysis")
        modalfrm.grid(row=0, column=3, sticky="nsew", padx=5)

        ttk.Button(modalfrm, text="Run Modal Analysis", command=self.run_modal).pack(fill="x", padx=6, pady=3)

        self.btn_end_modal = ttk.Button(
            modalfrm,
            text="End Modal Analysis",
            command=self.end_modal
        )
        self.btn_end_modal.pack(fill="x", padx=6, pady=3)

        ttk.Label(modalfrm, text="Mode").pack(anchor="w", padx=6)

        self.cmb_modal_mode = ttk.Combobox(
            modalfrm,
            textvariable=self.var_modal_mode,
            values=["Manual", "Automatic"],
            state="readonly"
        )
        self.cmb_modal_mode.pack(fill="x", padx=6)
        self.cmb_modal_mode.current(0)

        ttk.Label(modalfrm, text="Start @ (s)").pack(anchor="w", padx=6)
        self.entry_modal_start = ttk.Entry(modalfrm, textvariable=self.var_modal_start_time)
        self.entry_modal_start.pack(fill="x", padx=6)

        ttk.Label(modalfrm, text="Duration (s)").pack(anchor="w", padx=6)
        self.entry_modal_duration = ttk.Entry(modalfrm, textvariable=self.var_modal_duration)
        self.entry_modal_duration.pack(fill="x", padx=6)

        # connect mode switching AFTER widgets exist
        self.modal_trace = self.var_modal_mode.trace_add("write", self.on_modal_mode_change)
        self.on_modal_mode_change()

    def on_modal_mode_change(self, *_):
        mode = self.var_modal_mode.get()

        if mode == "Manual":
            self.entry_modal_start.config(state="disabled")
            self.entry_modal_duration.config(state="disabled")
            self.btn_end_modal.config(state="normal")  # ENABLE
        else:
            self.entry_modal_start.config(state="normal")
            self.entry_modal_duration.config(state="normal")
            self.btn_end_modal.config(state="disabled")  # DISABLE

    def _build_live_tab(self):

        # main figure
        self.fig_live = Figure(figsize=(10, 4), dpi=100)

        # two subplot layout (time + psd)
        self.ax_live = self.fig_live.add_subplot(121)
        self.ax_psd = self.fig_live.add_subplot(122)

        self.ax_live.set_title("Live Signal")
        self.ax_live.set_xlabel("Time (s)")
        self.ax_live.grid(True)

        self.ax_psd.set_title("PSD")
        self.ax_psd.set_xlabel("Frequency (Hz)")
        self.ax_psd.set_ylabel("PSD")
        self.ax_psd.grid(True)

        # hide PSD initially
        self.ax_psd.set_visible(False)

        self.update_y_axis_label()

        self.lines = []
        for ch in range(MAX_CHANNELS):
            line, = self.ax_live.plot([], [], lw=1)
            self.lines.append(line)

        self.canvas_live = FigureCanvasTkAgg(self.fig_live, master=self)
        self.canvas_live.get_tk_widget().pack(fill="both", expand=True)
        self.toggle_psd()
        self.update_legend()

    def update_legend(self):
        handles = []
        labels = []

        for ch in range(MAX_CHANNELS):
            if not self.var_enable[ch].get():
                continue

            handles.append(self.lines[ch])
            labels.append(self.var_name[ch].get())

        if handles:
            self.ax_live.legend(handles, labels, loc="upper right", fontsize=8)
        else:
            self.ax_live.legend_.remove() if self.ax_live.legend_ else None

    def compute_psd_last1(self):

        if not self.var_enable_psd.get():
            messagebox.showwarning("PSD", "Enable PSD first.")
            return

        fs = int(self.var_sample_rate.get())
        n = fs

        with self.buffer_lock:

            if len(self.time_buf) < n:
                messagebox.showwarning("PSD", "Not enough data yet.")
                return

        self.var_enable_psd.set(True)
        self.toggle_psd()

    def show_full_psd(self):

        import scipy.signal as signal

        fs = int(self.var_sample_rate.get())

        with self.buffer_lock:

            if len(self.time_buf_full) == 0:
                return

            self.ax_psd.cla()

            for ch in range(MAX_CHANNELS):

                if not self.var_enable[ch].get():
                    continue

                y = np.asarray(self.data_buf_full[ch])

                if len(y) < fs:
                    continue

                window_len = min(1024, len(y))
                window = signal.windows.hamming(window_len)

                f, Pxx = signal.welch(
                    y,
                    fs=fs,
                    window=window,
                    nperseg=window_len,
                    noverlap=window_len // 2,
                    nfft=window_len,
                    scaling="density"
                )

                self.ax_psd.plot(f, 10 * np.log10(Pxx))

        self.ax_psd.set_title("PSD (Full Run)")
        self.ax_psd.set_xlabel("Frequency (Hz)")
        self.ax_psd.set_ylabel("PSD (dB/Hz)")
        self.ax_psd.grid(True)

        self.canvas_live.draw_idle()

    def toggle_psd(self):

        if self.var_enable_psd.get():

            self.ax_psd.set_visible(True)

            self.ax_live.set_position([0.05, 0.1, 0.42, 0.85])
            self.ax_psd.set_position([0.55, 0.1, 0.42, 0.85])

        else:

            self.ax_psd.set_visible(False)

            self.ax_live.set_position([0.05, 0.1, 0.90, 0.85])

        self.canvas_live.draw_idle()


    def save_calibration(self):

        entry = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sensor1": {"bias": self.bias[0], "scale": self.scale[0]},
            "sensor2": {"bias": self.bias[2], "scale": self.scale[2]},
            "sensor3": {"bias": self.bias[4], "scale": self.scale[4]}
        }

        filename = "calibration_history.json"

        try:
            if os.path.isfile(filename):
                with open(filename, "r") as f:
                    history = json.load(f)
            else:
                history = []

            history.append(entry)

            with open(filename, "w") as f:
                json.dump(history, f, indent=2)

            print("Calibration saved with timestamp.")

        except Exception as e:
            print("Failed to save calibration:", e)

    def load_calibration(self):

        filename = "calibration_history.json"

        try:
            if not os.path.isfile(filename):
                return

            with open(filename, "r") as f:
                history = json.load(f)

            if not history:
                return

            last = history[-1]

            self.bias[0] = last["sensor1"]["bias"]
            self.scale[0] = last["sensor1"]["scale"]

            self.bias[2] = last["sensor2"]["bias"]
            self.scale[2] = last["sensor2"]["scale"]

            self.bias[4] = last["sensor3"]["bias"]
            self.scale[4] = last["sensor3"]["scale"]

            print("Last calibration loaded:", last)

        except Exception as e:
            print("Failed to load calibration:", e)

    def show_calibration_history(self):

        filename = "calibration_history.json"

        if not os.path.isfile(filename):
            messagebox.showinfo("Calibration", "No calibration history found.")
            return

        with open(filename, "r") as f:
            history = json.load(f)

        win = tk.Toplevel(self)
        win.title("Calibration History")
        win.geometry("700x300")

        columns = (
            "date",
            "s1_bias", "s1_scale",
            "s2_bias", "s2_scale",
            "s3_bias", "s3_scale"
        )

        tree = ttk.Treeview(win, columns=columns, show="headings")

        tree.heading("date", text="Date & Time")
        tree.heading("s1_bias", text="S1 Bias")
        tree.heading("s1_scale", text="S1 Scale")
        tree.heading("s2_bias", text="S2 Bias")
        tree.heading("s2_scale", text="S2 Scale")
        tree.heading("s3_bias", text="S3 Bias")
        tree.heading("s3_scale", text="S3 Scale")

        for entry in history:
            tree.insert("", "end", values=(
                entry["date"],
                entry["sensor1"]["bias"],
                entry["sensor1"]["scale"],
                entry["sensor2"]["bias"],
                entry["sensor2"]["scale"],
                entry["sensor3"]["bias"],
                entry["sensor3"]["scale"]
            ))

        tree.pack(fill="both", expand=True)

    def update_calibration_display(self):

        filename = "calibration_history.json"

        if not os.path.isfile(filename):
            return

        try:
            with open(filename, "r") as f:
                history = json.load(f)

            if not history:
                return

            last = history[-1]

            text = (
                f"Date: {last['date']}\n\n"
                f"Sensor 1  Bias: {last['sensor1']['bias']:.4f}  "
                f"Scale: {last['sensor1']['scale']:.4f}\n"
                f"Sensor 2  Bias: {last['sensor2']['bias']:.4f}  "
                f"Scale: {last['sensor2']['scale']:.4f}\n"
                f"Sensor 3  Bias: {last['sensor3']['bias']:.4f}  "
                f"Scale: {last['sensor3']['scale']:.4f}"
            )

            self.calib_info.set(text)

        except Exception as e:
            print("Failed to update calibration display:", e)

    def start_calibration(self):

        if not self.running:
            messagebox.showwarning("Calibration", "Start scan first.")
            return

        messagebox.showinfo(
            "Calibration",
            "Step 1:\nPlace sensors with +X UP and keep still.\nPress OK."
        )
        X_up = self._measure_avg_voltage()

        messagebox.showinfo(
            "Calibration",
            "Step 2:\nFlip sensors with +X DOWN.\nPress OK."
        )
        X_down = self._measure_avg_voltage()

        messagebox.showinfo(
            "Calibration",
            "Step 3:\nRotate sensors with +Y UP.\nPress OK."
        )
        Y_up = self._measure_avg_voltage()

        messagebox.showinfo(
            "Calibration",
            "Step 4:\nFlip sensors with +Y DOWN.\nPress OK."
        )
        Y_down = self._measure_avg_voltage()

        # ---- Calculate Bias & Scale ----
        for ch in range(MAX_CHANNELS):

            if ch % 2 == 0:  # X axes
                up = X_up[ch]
                down = X_down[ch]
            else:  # Y axes
                up = Y_up[ch]
                down = Y_down[ch]

            self.bias[ch] = (up + down) / 2.0
            self.scale[ch] = (up - down) / 2.0

        messagebox.showinfo(
            "Calibration",
            f"Calibration completed.\n\nBias:\n{self.bias}\n\nScale:\n{self.scale}"
        )
        self.save_calibration()
        self.update_calibration_display()

    def _measure_avg_voltage(self, seconds=2):

        enabled = [i for i in range(MAX_CHANNELS) if self.var_enable[i].get()]
        avg = np.zeros(MAX_CHANNELS)
        count = 0

        start = time.time()
        while time.time() - start < seconds:

            scan = self.board.a_in_scan_read(10, 0.2)
            if not scan.data:
                continue

            data = np.asarray(scan.data)
            nch = len(enabled)
            chans = [data[i::nch] for i in range(nch)]

            for i, ch in enumerate(enabled):
                avg[ch] += np.mean(chans[i])

            count += 1

        if count > 0:
            avg /= count

        return avg

    def start_scan(self):
        # ---- If already running, do nothing ----
        if self.running:
            return

        # ---- HARD STOP any leftover scan ----
        try:
            self.board.a_in_scan_stop()
            self.board.a_in_scan_cleanup()
        except Exception:
            pass

        # ---- Read & validate settings ----
        try:
            fs = int(self.var_sample_rate.get())
            if fs <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid input", "Sample rate must be a positive number.")
            return

        enabled = [i for i in range(MAX_CHANNELS) if self.var_enable[i].get()]
        if not enabled:
            messagebox.showwarning("No channels", "Enable at least one channel.")
            return

        # ---- RESET STATE (THIS IS THE KEY PART) ----
        self.running = False
        self.sample_index = 0
        self.var_status.set("Running")

        with self.buffer_lock:
            # Live buffers
            self.time_buf.clear()
            for ch in range(MAX_CHANNELS):
                self.data_buf[ch].clear()

            # Full buffers
            self.time_buf_full.clear()
            for ch in range(MAX_CHANNELS):
                self.data_buf_full[ch].clear()

        # ---- Reset plot ----
        for line in self.lines:
            line.set_data([], [])

        self.ax_live.set_xlim(0, LIVE_WINDOW_S)
        self.ax_live.set_ylim(-1.5, 1.5)

        self.canvas_live.draw_idle()

        self.start_time = time.perf_counter()
        self.running = True

        # ---- Start acquisition thread ----
        self.thread = threading.Thread(
            target=self._acquire,
            daemon=True
        )
        self.thread.start()
        self.scan_saved = False


    def stop_scan(self):
        if not self.running:
            return

        self.running = False
        self.var_status.set("Stopping...")

        # wait for acquisition thread to exit
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join(timeout=1.0)

        try:
            self.board.a_in_scan_stop()
            self.board.a_in_scan_cleanup()
        except Exception:
            pass

        self.var_status.set("Stopped")

        # ---- clear plot immediately ----
        for line in self.lines:
            line.set_data([], [])

        self.ax_live.set_xlim(0, 1)
        self.ax_live.set_ylim(-1.5, 1.5)

        self.canvas_live.draw_idle()

        # ---- DEBUG (temporary) ----
        print("Stop pressed")
        print("Export enabled:", self.var_export.get())
        print("Samples in buffer:", len(self.time_buf))

        # ---- EXPORT AFTER STOP ----
        if len(self.time_buf_full) > 0 and self.var_enable_psd.get():
            self.after(100, self.show_full_psd)

        if self.var_export.get() and len(self.time_buf_full) > 0:
            self.after(1200, self.export_scanned_data)

    def calibrate_offset(self, enabled, samples=50):
        """
        Measure zero-g voltage offset for each enabled channel.
        Assumes sensor is stationary during calibration.
        """
        offset_sum = {ch: 0.0 for ch in enabled}
        count = 0

        while count < samples:
            scan = self.board.a_in_scan_read(1, 0.1)
            if not scan.data:
                continue

            row = np.asarray(scan.data)
            for i, ch in enumerate(enabled):
                offset_sum[ch] += row[i]

            count += 1

        for ch in enabled:
            self.channel_offset[ch] = offset_sum[ch] / samples

    def _acquire(self):
        fs = int(self.var_sample_rate.get())
        sensitivity = float(self.var_sensitivity.get())
        dt = 1.0 / fs
        try:
            run_time = float(self.var_run_time.get())
        except Exception:
            run_time = 0  # 0 = run forever

        enabled = [i for i in range(MAX_CHANNELS) if self.var_enable[i].get()]
        nch = len(enabled)
        channel_mask = sum(1 << ch for ch in enabled)

        self.board.a_in_scan_start(
            channel_mask,
            0,
            fs,
            OptionFlags.CONTINUOUS
        )

        t0 = time.perf_counter()

        try:
            while True:

                if not self.running:
                    break
                # ---- AUTO STOP BASED ON RUN TIME ----
                if run_time > 0:
                    elapsed = time.perf_counter() - self.start_time
                    if elapsed >= run_time:
                        print("Auto stop: run time reached")

                        # stop hardware safely
                        try:
                            self.board.a_in_scan_stop()
                            self.board.a_in_scan_cleanup()
                        except Exception:
                            pass

                        self.running = False

                        # trigger export automatically if enabled
                        if self.var_export.get():
                            self.after(0, self.export_scanned_data)

                        break

                samples_per_read = max(500, int(fs * 0.2))
                try:
                    scan = self.board.a_in_scan_read(samples_per_read, 0.2)
                except Exception:
                    break
                if scan.hardware_overrun or scan.buffer_overrun:
                    print("WARNING: DAQ buffer overrun detected")

                if not scan.data:
                    continue

                data = np.asarray(scan.data)

                # Split interleaved MCC data into channels
                chans = []

                for i in range(nch):
                    chans.append(data[i::nch])

                ns = len(chans[0])
                idx = np.arange(self.sample_index, self.sample_index + ns)
                t = idx * dt
                self.sample_index += ns

                y_out = {}

                for i, ch in enumerate(enabled):

                    v = chans[i]

                    if self.var_unit.get() == "g":

                        scale = self.scale[ch]

                        if abs(scale) < 1e-6:
                            scale = 0.08

                        y = (v - self.bias[ch]) / scale

                    else:
                        y = v

                    y_out[ch] = y.tolist()

                t_out = t.tolist()

                # -------- minimal lock section --------
                with self.buffer_lock:
                    # ---- FULL scan buffers (never trimmed) ----
                    self.time_buf_full.extend(t_out)
                    for ch, y in y_out.items():
                        self.data_buf_full[ch].extend(y)

                    # LIMIT FULL BUFFER SIZE(RAM PROTECTION)
                    MAX_FULL_SAMPLES = int(fs * 1800)  # keep last 30 minutes

                    if len(self.time_buf_full) > MAX_FULL_SAMPLES:
                        self.time_buf_full = self.time_buf_full[-MAX_FULL_SAMPLES:]
                        for ch in range(MAX_CHANNELS):
                            self.data_buf_full[ch] = self.data_buf_full[ch][-MAX_FULL_SAMPLES:]

                    # ---- LIVE buffers (rolling, trimmed) ----
                    self.time_buf.extend(t_out)
                    if len(self.time_buf) > MAX_BUFFER_SAMPLES:
                        self.time_buf = self.time_buf[-MAX_BUFFER_SAMPLES:]

                    for ch, y in y_out.items():
                        self.data_buf[ch].extend(y)
                        if len(self.data_buf[ch]) > MAX_BUFFER_SAMPLES:
                            self.data_buf[ch] = self.data_buf[ch][-MAX_BUFFER_SAMPLES:]

                time.sleep(0)

        finally:
            try:
                self.board.a_in_scan_stop()
                self.board.a_in_scan_cleanup()
            except Exception:
                pass
            self.running = False

    def export_scanned_data(self):
        if not self.time_buf_full:
            messagebox.showwarning(
                "Export",
                "No data available to export."
            )
            return

        folder = filedialog.askdirectory(
            parent=self,
            title="Select folder to save scanned data",
            mustexist=True
        )
        if not folder:
            return

        data = {}
        for ch in range(MAX_CHANNELS):
            if not self.var_enable[ch].get():
                continue
            data[self.var_name[ch].get()] = np.asarray(
                self.data_buf_full[ch], dtype=float
            )

        time_arr = np.asarray(self.time_buf_full, dtype=float)

        min_len = min(len(time_arr), *(len(v) for v in data.values()))
        time_arr = time_arr[:min_len]
        for k in data:
            data[k] = data[k][:min_len]

        df = pd.DataFrame(data)
        df.insert(0, "Time_s", time_arr)

        ts = time.strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(folder, f"Data_{ts}.csv")

        df.to_csv(filepath, index=False)

        self.scan_saved = True

        messagebox.showinfo(
            "Export complete",
            f"Data exported to:\n{filepath}"
        )

    def update_y_axis_label(self):
        if self.var_unit.get() == "g":
            self.ax_live.set_ylabel("Acceleration (g)")
        else:
            self.ax_live.set_ylabel("Amplitude (V)")

    def update_live_plot(self):

        # keep loop alive ALWAYS
        if self.winfo_exists():
            self.after(PLOT_INTERVAL_MS, self.update_live_plot)

        # only draw when running
        if not self.running:
            return

        if len(self.time_buf) == 0:
            return

        self.update_y_axis_label()

        try:
            fs = int(self.var_sample_rate.get())
        except Exception:
            fs = 200

        n_live = int(LIVE_WINDOW_S * fs)

        with self.buffer_lock:

            if len(self.time_buf) < 10:
                return

            t = np.asarray(self.time_buf[-n_live:])

            ybufs = []

            for ch in range(MAX_CHANNELS):

                if len(self.data_buf[ch]) == 0:
                    ybufs.append(np.array([]))
                else:
                    ybufs.append(np.asarray(self.data_buf[ch][-n_live:]))

        # Reduce points for faster drawing
        decim = max(1, int(fs / 150))

        for ch in range(MAX_CHANNELS):

            if not self.var_enable[ch].get():
                self.lines[ch].set_data([], [])
                continue

            y = ybufs[ch]

            if len(y) == 0:
                self.lines[ch].set_data([], [])
                continue

            n = min(len(t), len(y))

            t_plot = t[:n:decim]
            y_plot = y[:n:decim]

            if len(t_plot) < 5:
                self.lines[ch].set_data([], [])
                continue

            self.lines[ch].set_data(t_plot, y_plot)

        if len(t) > 0:
            self.ax_live.set_xlim(t[-1] - LIVE_WINDOW_S, t[-1])

        self.ax_live.set_ylim(-1.5, 1.5)

        # ---- PSD plotting ----
        if self.var_enable_psd.get():

            import scipy.signal as signal

            self.ax_psd.cla()

            for ch in range(MAX_CHANNELS):

                if not self.var_enable[ch].get():
                    continue

                y = np.asarray(self.data_buf[ch][-min(fs, len(self.data_buf[ch])):])

                if len(y) < fs:
                    continue

                window = signal.windows.hamming(len(y))

                f, Pxx = signal.welch(
                    y,
                    fs=fs,
                    window=window,
                    nperseg=len(y),
                    noverlap=len(y) // 2,
                    nfft=len(y),
                    scaling="density"
                )

                self.ax_psd.plot(f, 10 * np.log10(Pxx))

            self.ax_psd.set_title("PSD (Last 1 sec)")
            self.ax_psd.set_xlabel("Frequency (Hz)")
            self.ax_psd.set_ylabel("PSD (dB/Hz)")
            self.ax_psd.grid(True)
            self.ax_psd.set_xlim(0, fs / 2)

        self.canvas_live.draw_idle()

    def run_modal(self):

        # ---- Scan MUST be running ----
        if not self.running:
            messagebox.showwarning(
                "Modal Analysis",
                "Start acquisition before modal analysis."
            )
            return

        mode = self.var_modal_mode.get()

        # ================= MANUAL MODE =================
        if mode == "Manual":
            if not self.time_buf_full:
                messagebox.showwarning(
                    "Modal Analysis",
                    "No data available yet."
                )
                return

            # Ask ONCE where to save modal data
            modal_folder = filedialog.askdirectory(
                title="Select folder to save MODAL data"
            )
            if not modal_folder:
                return

            self.modal_save_folder = modal_folder
            self.modal_capture_start = self.time_buf_full[-1]

            messagebox.showinfo(
                "Modal Analysis",
                "Manual modal capture STARTED.\n\n"
                "Excite the structure and click 'End Modal Analysis'."
            )
            return

        # ================= AUTOMATIC MODE =================
        try:
            start_time = float(self.var_modal_start_time.get())
            duration = float(self.var_modal_duration.get())
            if start_time < 0 or duration <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Modal Analysis",
                "Invalid start time or duration."
            )
            return

        self.modal_capture_start = None
        self.modal_capture_end = start_time + duration

        messagebox.showinfo(
            "Modal Analysis",
            f"Automatic modal scheduled:\n\n"
            f"Start @ {start_time:.1f} s\n"
            f"Duration {duration:.1f} s"
        )

        def wait_until_done():
            if not self.running:
                return

            if not self.time_buf_full:
                self.after(200, wait_until_done)
                return

            current_time = self.time_buf_full[-1]

            # ---- mark actual modal start ----
            if self.modal_capture_start is None and current_time >= start_time:
                self.modal_capture_start = current_time
                messagebox.showinfo(
                    "Modal Analysis",
                    "Automatic modal capture STARTED."
                )

            # ---- end modal when window complete ----
            if self.modal_capture_start is not None and current_time >= self.modal_capture_end:
                self.end_modal()
            else:
                self.after(200, wait_until_done)

    def end_modal(self):
        mode = self.var_modal_mode.get()

        if self.modal_capture_start is None:
            if mode == "Manual":
                messagebox.showwarning(
                    "Modal Analysis",
                    "Manual modal capture was not started.\n\n"
                    "Click 'Run Modal Analysis' before ending."
                )
            else:
                messagebox.showwarning(
                    "Modal Analysis",
                    "Automatic modal analysis has not started yet.\n"
                    "Please wait until the scheduled window completes."
                )
            return

        t_start = self.modal_capture_start
        self.modal_capture_start = None

        # ================= GET FULL DATA =================
        with self.buffer_lock:
            t_all = np.asarray(self.time_buf_full, dtype=float)
            y_all = [
                np.asarray(self.data_buf_full[ch], dtype=float)
                for ch in range(MAX_CHANNELS)
            ]

        if len(t_all) == 0:
            messagebox.showwarning(
                "Modal Analysis",
                "No data available."
            )
            return

        t_end = t_all[-1]
        mask = (t_all >= t_start) & (t_all <= t_end)

        if not np.any(mask):
            messagebox.showwarning(
                "Modal Analysis",
                "No samples found in modal window."
            )
            return

        # ================= BUILD MODAL DATA =================
        data = {}

        for ch in range(MAX_CHANNELS):
            if not self.var_enable[ch].get():
                continue

            y = y_all[ch][mask]
            if len(y) == 0:
                continue

            # remove DC offset
            y = y - np.mean(y)
            data[self.var_name[ch].get()] = y

        # ONLY CHANNEL DATA (NO TIME COLUMN)
        df = pd.DataFrame(data)



        # ================= SAVE MODAL EXCEL =================
        ts = time.strftime("%Y%m%d_%H%M%S")
        modal_excel_path = os.path.join(
            self.modal_save_folder,
            f"ModalData_{ts}.xlsx"
        )
        df.to_excel(modal_excel_path, index=False, header=False)

        # ================= UPDATE CONFIG EXCEL =================
        self.update_modal_excel_datapath(modal_excel_path)

        # ================= RUN FIXED MODAL SCRIPT =================
        script = self.modal_script_path
        print("DEBUG: end_modal reached")
        print("DEBUG: script path =", script)
        print("DEBUG: script exists =", os.path.isfile(script))

        if not self.modal_config_path:
            messagebox.showerror("Modal Analysis", "Config Excel path is not set.")
            return

        env = os.environ.copy()
        env["SSI_DEBUG"] = "1"

        print("DEBUG: launching start_ssi_cov NOW")

        subprocess.Popen(
            ["python3", script, self.modal_config_path]
        )

        messagebox.showinfo(
            "Modal Analysis",
            "Modal analysis ended successfully."
        )


    def update_modal_excel_datapath(self, excel_path):
        try:
            wb = load_workbook(self.modal_config_path)
            ws = wb.active

            ws["C3"] = excel_path  # Excel data file
            ws["D3"] = "excel"  # tell loader to read Excel

            wb.save(self.modal_config_path)

        except Exception as e:
            messagebox.showerror(
                "Modal Analysis",
                f"Failed to update modal Excel:\n{e}"
            )


if __name__ == "__main__":
    app = MCC128_GUI()
    app.mainloop()
