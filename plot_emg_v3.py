"""
plot_emg_v3.py
Next-generation EMG + IMU Analysis & Visualization Tool (Wang 2025 & SENIAM).

New in v3 (keeps v1/v2 scripts completely untouched):
1. Native Delsys / QuickDAQ `.hpf` (`datx`) binary reader (EMG + IMU ACC/GYRO)
   alongside full backwards-compatibility with `.csv` files.
2. Reads and visualizes IMU channels (`ACC X/Y/Z` in G, `GYRO X/Y/Z` in deg/s)
   including resultant acceleration |ACC| and angular velocity |GYRO| aligned with EMG.
3. Muscle Placement Reminder & Interactive Verification:
   - Displays a signal activity diagnostic table (EMG + IMU per sensor) to help
     identify active vs. unused sensors.
   - Reminds the user to verify which sensor corresponds to which muscle, with
     movement/tap-test hints and persistent `[CHECK MUSCLE!]` warnings on plots
     until confirmed.
   - Supports saving/loading `<trial>_muscle_map.json` and `--map` CLI overrides.
4. Safe voltage scaling (V -> mV) and MVC normalization without clamping small units.
5. `--export-csv` mode works with Python stdlib only (no external packages needed).
"""

import argparse
import array
import csv
import json
import math
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET

try:
    import numpy as np
except ImportError:
    np = None

try:
    import matplotlib.pyplot as plt
    from scipy.signal import butter, filtfilt
except ImportError:
    plt = None
    butter = None
    filtfilt = None


# Ensure UTF-8 output in Windows command prompt / PowerShell
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if plt is not None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei",
        "PingFang TC",
        "SimHei",
        "DejaVu Sans",
        "Arial",
        "sans-serif",
    ]
    plt.rcParams["axes.unicode_minus"] = False


# --- MUSCLE REFERENCE DEFINITIONS (Wang 2025 & Legacy) ---
MUSCLE_CATALOG = {
    "PT":   {"abbr": "PT",   "name_en": "Pronator Teres",              "name_zh": "旋前圓肌",     "role": "Forearm pronation (前臂內旋)",           "color": "#1f77b4"},
    "FCU":  {"abbr": "FCU",  "name_en": "Flexor Carpi Ulnaris",        "name_zh": "尺側屈腕肌",   "role": "Wrist flexion + ulnar dev. (屈腕/尺偏)",  "color": "#d62728"},
    "FCR":  {"abbr": "FCR",  "name_en": "Flexor Carpi Radialis",       "name_zh": "撓側屈腕肌",   "role": "Wrist flexion + radial dev. (屈腕/撓偏)", "color": "#ff7f0e"},
    "ECRB": {"abbr": "ECRB", "name_en": "Extensor Carpi Radialis Br.", "name_zh": "短撓側伸腕肌", "role": "Wrist extension/stabilization (伸腕)",    "color": "#2ca02c"},
    "SP":   {"abbr": "SP",   "name_en": "Supinator",                   "name_zh": "旋後肌",       "role": "Forearm supination (前臂外旋)",          "color": "#9467bd"},
}

FIVE_MUSCLE_ORDER = ["PT", "FCU", "FCR", "ECRB", "SP"]
LEGACY_THREE_ORDER = ["FCR", "FCU", "ECRB"]
FALLBACK_COLORS = ["#1f77b4", "#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
MVC_CONFIG_FILE = "mvc_calibration.json"

HPF_DTYPE_MAP = {
    "Float": ("f", 4),
    "Double": ("d", 8),
    "Int32": ("i", 4),
    "UInt32": ("I", 4),
    "Int16": ("h", 2),
    "UInt16": ("H", 2),
}


def require_analysis_deps():
    """Raises a clear error if numpy/scipy/matplotlib are missing for plotting."""
    missing = []
    if np is None:
        missing.append("numpy")
    if butter is None or filtfilt is None:
        missing.append("scipy")
    if plt is None:
        missing.append("matplotlib")
    if missing:
        raise RuntimeError(
            f"Missing required Python packages for signal processing/plotting: {', '.join(missing)}.\n"
            "Install them with: pip install -r requirements.txt\n"
            "(Tip: `--export-csv` and `--inspect` work without external packages.)"
        )


def _extract_xml_block(raw_bytes):
    """Extracts UTF-8 XML text starting at the first '<' up to trailing null padding."""
    start = raw_bytes.find(b"<")
    if start < 0:
        return ""
    xml_bytes = raw_bytes[start:].split(b"\x00", 1)[0]
    return xml_bytes.decode("utf-8", errors="ignore")


def _classify_channel(name, unit):
    """Classifies a channel name/unit into 'emg', 'acc', 'gyro', or 'other'."""
    upper_name = name.upper()
    upper_unit = (unit or "").upper()
    if "EMG" in upper_name or upper_unit in ("V", "MV", "UV"):
        return "emg"
    if "ACC" in upper_name or upper_unit in ("G", "M/S^2", "M/S2"):
        return "acc"
    if "GYRO" in upper_name or upper_unit in ("DEG_S", "DEG/S", "RAD/S"):
        return "gyro"
    return "other"


def _sensor_group_name(channel_name):
    """Extracts sensor prefix like 'Avanti Sensor 1' from 'Avanti Sensor 1: EMG 1'."""
    if ":" in channel_name:
        return channel_name.split(":", 1)[0].strip()
    return channel_name.strip()


def _axis_name(channel_name):
    """Extracts axis suffix ('X', 'Y', 'Z', or short name) from channel name."""
    tail = channel_name.split(":", 1)[1].strip() if ":" in channel_name else channel_name.strip()
    for axis in ("X", "Y", "Z"):
        if tail.upper().endswith(f" {axis}") or tail.upper() == axis:
            return axis
    return tail


def load_hpf(filename):
    """
    Parses a Delsys / QuickDAQ `.hpf` (`datx`) binary recording.

    Returns a dict with:
      - header: dict of HeaderInfoV1 XML tags (RecordingDate, Comments, ...)
      - channels: list of channel dicts with metadata, raw list/array, unit, category, time_ms, effective_fs
      - sensors: ordered dict mapping sensor_name -> {'emg': [...], 'acc': {...}, 'gyro': {...}, 'active': bool}
      - grid_fs: highest PerChannelSampleRate across channels
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File '{filename}' not found.")

    with open(filename, "rb") as f:
        data = f.read()

    if len(data) < 32:
        raise ValueError(f"'{filename}' is too small to be a valid HPF file.")

    header_info = {}
    channel_defs = []
    raw_buffers = []

    offset = 0
    total_len = len(data)
    while offset + 16 <= total_len:
        cid, csize = struct.unpack_from("<QQ", data, offset)
        if csize == 0 or offset + csize > total_len:
            break

        if cid == 0x1000:
            if data[offset + 16 : offset + 20] != b"datx":
                raise ValueError(f"Unsupported HPF magic in '{filename}' (expected 'datx').")
            xml_str = _extract_xml_block(data[offset + 20 : offset + csize])
            if xml_str:
                try:
                    root = ET.fromstring(xml_str)
                    header_info = {el.tag: (el.text or "").strip() for el in root}
                except ET.ParseError:
                    pass

        elif cid == 0x2000:
            xml_str = _extract_xml_block(data[offset + 24 : offset + csize])
            root = ET.fromstring(xml_str)
            for idx, ch_el in enumerate(root.findall("ChannelInformation")):
                name = (ch_el.findtext("Name") or f"Channel {idx + 1}").strip()
                unit = (ch_el.findtext("Unit") or "").strip()
                dtype = (ch_el.findtext("DataType") or "Float").strip()
                sr_txt = ch_el.findtext("PerChannelSampleRate") or "1000.0"
                try:
                    sr = float(sr_txt)
                except ValueError:
                    sr = 1000.0

                type_code, elem_size = HPF_DTYPE_MAP.get(dtype, ("f", 4))
                channel_defs.append({
                    "index": idx,
                    "name": name,
                    "internal_name": (ch_el.findtext("InternalName") or name).strip(),
                    "sensor": _sensor_group_name(name),
                    "axis": _axis_name(name),
                    "category": _classify_channel(name, unit),
                    "unit": unit,
                    "raw_unit": unit,
                    "data_type": dtype,
                    "type_code": type_code,
                    "elem_size": elem_size,
                    "xml_sample_rate": sr,
                })
                raw_buffers.append(array.array(type_code))

        elif cid == 0x3000 and channel_defs:
            # Subheader: <Q start_idx, <I reserved, <I n_channels
            _, _, n_ch = struct.unpack_from("<QII", data, offset + 16)
            count = min(n_ch, len(channel_defs))
            pairs = struct.unpack_from("<" + "II" * count, data, offset + 32)
            for i in range(count):
                rel_off = pairs[2 * i]
                byte_len = pairs[2 * i + 1]
                if byte_len <= 0:
                    continue
                abs_start = offset + rel_off
                abs_end = abs_start + byte_len
                if abs_end > offset + csize:
                    continue
                arr = array.array(channel_defs[i]["type_code"])
                arr.frombytes(data[abs_start:abs_end])
                raw_buffers[i].extend(arr)

        offset += csize

    if not channel_defs:
        raise ValueError(f"No channel metadata found in HPF file '{filename}'.")

    max_len = max((len(buf) for buf in raw_buffers), default=0)
    grid_fs = max((ch["xml_sample_rate"] for ch in channel_defs), default=1000.0)
    total_dur_s = (max_len / grid_fs) if (max_len > 0 and grid_fs > 0) else 0.0

    sensors = {}
    for i, ch in enumerate(channel_defs):
        vals = raw_buffers[i]
        n_samp = len(vals)

        # SHPF->HPF conversion pads lower-rate channels (e.g. 148.15 Hz IMU) with trailing
        # zeros up to max_len. Trim trailing zero padding when it matches native duration.
        expected_n = int(round(total_dur_s * ch["xml_sample_rate"])) if total_dur_s > 0 else n_samp
        if (
            n_samp == max_len
            and 0 < expected_n < n_samp
            and ch["xml_sample_rate"] < grid_fs * 0.99
            and not any(vals[expected_n:])
        ):
            vals = vals[:expected_n]
            n_samp = expected_n
            eff_fs = ch["xml_sample_rate"]
        elif n_samp == max_len and max_len > 0:
            eff_fs = grid_fs
        else:
            eff_fs = ch["xml_sample_rate"]

        # Convert Volts -> millivolts for EMG readability & clean MVC normalization
        scale = 1.0
        if ch["category"] == "emg" and ch["unit"].upper() == "V":
            scale = 1000.0
            ch["unit"] = "mV"

        if np is not None:
            arr_np = np.asarray(vals, dtype=float) * scale
            if n_samp > 0:
                vmin = float(np.nanmin(arr_np))
                vmax = float(np.nanmax(arr_np))
                vrms = float(np.sqrt(np.nanmean(arr_np ** 2)))
            else:
                vmin = vmax = vrms = 0.0
            time_ms = np.arange(n_samp, dtype=float) * (1000.0 / eff_fs)
            ch["values"] = arr_np
            ch["time_ms"] = time_ms
        else:
            scaled = [v * scale for v in vals]
            vmin = min(scaled) if n_samp else 0.0
            vmax = max(scaled) if n_samp else 0.0
            vrms = math.sqrt(sum(v * v for v in scaled) / n_samp) if n_samp else 0.0
            ch["values"] = scaled
            ch["time_ms"] = [k * (1000.0 / eff_fs) for k in range(n_samp)]

        ch["num_samples"] = n_samp
        ch["effective_fs"] = eff_fs
        ch["min"] = vmin
        ch["max"] = vmax
        ch["rms"] = vrms
        ch["is_active"] = (n_samp > 0) and (abs(vmax - vmin) > 1e-12)

        s_name = ch["sensor"]
        if s_name not in sensors:
            sensors[s_name] = {"emg": [], "acc": {}, "gyro": {}, "other": [], "active": False}
        if ch["category"] == "emg":
            sensors[s_name]["emg"].append(ch)
        elif ch["category"] == "acc":
            sensors[s_name]["acc"][ch["axis"]] = ch
        elif ch["category"] == "gyro":
            sensors[s_name]["gyro"][ch["axis"]] = ch
        else:
            sensors[s_name]["other"].append(ch)
        if ch["is_active"]:
            sensors[s_name]["active"] = True

    return {
        "source_type": "hpf",
        "filename": filename,
        "header": header_info,
        "channels": channel_defs,
        "sensors": sensors,
        "grid_fs": grid_fs,
    }


def load_csv_as_dataset(filename, explicit_trigger_idx=None):
    """
    Loads a legacy/v2 CSV file into the same unified dataset structure as `load_hpf`.
    """
    require_analysis_deps()
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File '{filename}' not found.")

    time_list = []
    channels_raw = []
    with open(filename, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            try:
                values = [float(v.strip()) for v in row if v.strip() != ""]
                if len(values) >= 2:
                    time_list.append(values[0])
                    while len(channels_raw) < len(values) - 1:
                        channels_raw.append([])
                    for idx, val in enumerate(values[1:]):
                        channels_raw[idx].append(val)
            except ValueError:
                continue

    if not time_list:
        raise ValueError(f"No valid numerical data found in '{filename}'.")

    time_arr = np.asarray(time_list, dtype=float)
    diffs = np.diff(time_arr)
    pos_diffs = diffs[diffs > 0]
    fs = 1000.0 / float(np.median(pos_diffs)) if len(pos_diffs) else 100.0

    # Separate trigger channel (same logic as plot_emg_v2)
    ch_arrays = [np.asarray(c, dtype=float) for c in channels_raw]
    trig_idx = None
    if explicit_trigger_idx is not None and 0 <= explicit_trigger_idx < len(ch_arrays):
        trig_idx = explicit_trigger_idx
    elif len(ch_arrays) == 6:
        trig_idx = 5
    else:
        for idx, ch in enumerate(ch_arrays):
            if len(ch) > 10:
                uniq = np.unique(ch)
                if len(uniq) <= 4 and (np.max(uniq) - np.min(uniq)) >= 0.8:
                    trig_idx = idx
                    break

    trigger_times = []
    if trig_idx is not None:
        trig_data = ch_arrays[trig_idx]
        thresh = (np.max(trig_data) + np.min(trig_data)) / 2.0
        binary = (trig_data > thresh).astype(int)
        rising = np.where(np.diff(binary) == 1)[0] + 1
        trigger_times = [float(time_arr[k]) for k in rising]

    emg_arrays = [ch for idx, ch in enumerate(ch_arrays) if idx != trig_idx]
    n_emg = len(emg_arrays)

    # Default legacy/v2 channel names if 3 or 5 channels
    if n_emg == 5:
        default_names = FIVE_MUSCLE_ORDER
    elif n_emg == 3:
        default_names = LEGACY_THREE_ORDER
    elif n_emg == 2:
        default_names = LEGACY_THREE_ORDER[:2]
    else:
        default_names = [f"CH{i + 1}" for i in range(n_emg)]

    channels = []
    sensors = {}
    for i, arr in enumerate(emg_arrays):
        sensor_name = f"CSV Channel {i + 1} ({default_names[i]})"
        ch_dict = {
            "index": i,
            "name": sensor_name,
            "internal_name": default_names[i],
            "sensor": sensor_name,
            "axis": "EMG",
            "category": "emg",
            "unit": "ADC",
            "raw_unit": "ADC",
            "effective_fs": fs,
            "xml_sample_rate": fs,
            "num_samples": len(arr),
            "values": arr,
            "time_ms": time_arr,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "rms": float(np.sqrt(np.mean(arr ** 2))),
            "is_active": bool(np.ptp(arr) > 1e-12),
            "default_muscle": default_names[i] if default_names[i] in MUSCLE_CATALOG else None,
        }
        channels.append(ch_dict)
        sensors[sensor_name] = {"emg": [ch_dict], "acc": {}, "gyro": {}, "other": [], "active": ch_dict["is_active"]}

    return {
        "source_type": "csv",
        "filename": filename,
        "header": {},
        "channels": channels,
        "sensors": sensors,
        "grid_fs": fs,
        "trigger_times": trigger_times,
    }


def load_emg_dataset(filename, explicit_trigger_idx=None):
    """Dispatches `.hpf` vs `.csv` loading automatically based on file extension."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".hpf":
        return load_hpf(filename)
    return load_csv_as_dataset(filename, explicit_trigger_idx=explicit_trigger_idx)


def export_dataset_to_csv(dataset, out_csv_path=None):
    """Exports all parsed channels from an HPF/CSV dataset to a CSV file (stdlib-only)."""
    if out_csv_path is None:
        out_csv_path = os.path.splitext(dataset["filename"])[0] + "_exported.csv"

    channels = dataset["channels"]
    max_len = max((ch["num_samples"] for ch in channels), default=0)
    if max_len == 0:
        raise ValueError("Dataset contains no samples to export.")

    # Group channels by effective sample rate so multi-rate EMG & IMU keep true timestamps
    rate_groups = {}
    for ch in channels:
        rate_key = round(ch["effective_fs"], 3)
        rate_groups.setdefault(rate_key, []).append(ch)
    multi_rate = len(rate_groups) > 1

    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["# Source", os.path.basename(dataset["filename"])])
        if dataset["header"].get("RecordingDate"):
            writer.writerow(["# RecordingDate", dataset["header"]["RecordingDate"]])

        header_row = []
        for rate_key, grp in rate_groups.items():
            t_col = f"Time_ms ({rate_key:.2f} Hz)" if multi_rate else "Time_ms"
            header_row.append(t_col)
            header_row.extend(f"{ch['name']} [{ch['unit']}]" for ch in grp)
        writer.writerow(header_row)

        for row_idx in range(max_len):
            row = []
            for rate_key, grp in rate_groups.items():
                grp_max = max(ch["num_samples"] for ch in grp)
                if row_idx < grp_max:
                    row.append(f"{float(grp[0]['time_ms'][row_idx]):.4f}")
                else:
                    row.append("")
                for ch in grp:
                    if row_idx < ch["num_samples"]:
                        row.append(f"{float(ch['values'][row_idx]):.8g}")
                    else:
                        row.append("")
            writer.writerow(row)

    print(f"[Exported CSV] {out_csv_path} ({max_len} rows, {len(channels)} channels)")
    return out_csv_path


# --- SIGNAL PROCESSING ---
def process_emg_signal(raw_data, fs, cutoff_envelope=6.0):
    """
    Standard Biomechanics EMG Signal Processing Pipeline:
    1. DC offset removal (first 10% or 200 samples)
    2. Zero-phase 20–450 Hz Butterworth bandpass filter (when fs allows)
    3. Full-wave rectification
    4. Linear envelope via zero-phase Butterworth low-pass filter (default 6 Hz)
    """
    require_analysis_deps()
    raw_arr = np.asarray(raw_data, dtype=float)
    n_samples = len(raw_arr)
    if n_samples == 0:
        return raw_arr

    baseline_len = min(200, max(10, int(n_samples * 0.1)))
    centered = raw_arr - np.mean(raw_arr[:baseline_len])

    nyquist = 0.5 * fs
    filtered = centered
    if fs >= 100.0 and nyquist > 20.0:
        low_cut = 20.0
        high_cut = min(450.0, nyquist * 0.95)
        if high_cut > low_cut:
            try:
                b, a = butter(2, [low_cut / nyquist, high_cut / nyquist], btype="bandpass")
                filtered = filtfilt(b, a, centered)
            except Exception:
                filtered = centered

    rectified = np.abs(filtered)
    actual_cutoff = min(cutoff_envelope, nyquist * 0.4)
    if actual_cutoff > 0 and n_samples > 15:
        try:
            b_low, a_low = butter(2, actual_cutoff / nyquist, btype="lowpass")
            envelope = np.maximum(0.0, filtfilt(b_low, a_low, rectified))
        except Exception:
            win = max(5, int(fs * 0.1))
            envelope = np.convolve(rectified, np.ones(win) / win, mode="same")
    else:
        win = max(5, int(fs * 0.1))
        envelope = np.convolve(rectified, np.ones(win) / win, mode="same")
    return envelope


def compute_imu_resultants(sensor_dict):
    """
    Computes resultant |ACC| (G) and |GYRO| (deg/s) for a sensor dict if axes exist.
    Returns (acc_time_ms, acc_mag, gyro_time_ms, gyro_mag).
    """
    require_analysis_deps()
    acc_axes = [sensor_dict["acc"][ax] for ax in ("X", "Y", "Z") if ax in sensor_dict["acc"]]
    acc_t, acc_mag = None, None
    if acc_axes:
        min_len = min(len(a["values"]) for a in acc_axes)
        if min_len > 0:
            acc_t = acc_axes[0]["time_ms"][:min_len]
            sq = sum(np.asarray(a["values"][:min_len], dtype=float) ** 2 for a in acc_axes)
            acc_mag = np.sqrt(sq)

    gyro_axes = [sensor_dict["gyro"][ax] for ax in ("X", "Y", "Z") if ax in sensor_dict["gyro"]]
    gyro_t, gyro_mag = None, None
    if gyro_axes:
        min_len = min(len(g["values"]) for g in gyro_axes)
        if min_len > 0:
            gyro_t = gyro_axes[0]["time_ms"][:min_len]
            sq = sum(np.asarray(g["values"][:min_len], dtype=float) ** 2 for g in gyro_axes)
            gyro_mag = np.sqrt(sq)

    return acc_t, acc_mag, gyro_t, gyro_mag


# --- MUSCLE REMINDER & MAPPING ---
def _muscle_map_path(filename):
    return os.path.splitext(filename)[0] + "_muscle_map.json"


def _parse_cli_map(map_args):
    """Parses CLI `--map S1=FCR 2=FCU 'Avanti Sensor 3'=ECRB` into a lookup dict."""
    parsed = {}
    if not map_args:
        return parsed
    for item in map_args:
        for pair in item.split(","):
            if "=" not in pair:
                continue
            k, v = pair.split("=", 1)
            parsed[k.strip()] = v.strip()
    return parsed


def _match_sensor_key(sensor_name, mapping):
    """Matches a sensor name against exact name, number ('1', 'S1', 'Sensor 1'), or index."""
    if sensor_name in mapping:
        return mapping[sensor_name]
    m = re.search(r"(\d+)$", sensor_name)
    if m:
        num = m.group(1)
        for candidate in (num, f"S{num}", f"s{num}", f"Sensor {num}", f"CH{num}"):
            if candidate in mapping:
                return mapping[candidate]
    return None


def _build_muscle_meta(sensor_name, ch_idx, assigned_label, verified):
    """Creates display metadata (label, color, verified status) for an EMG channel."""
    color = FALLBACK_COLORS[ch_idx % len(FALLBACK_COLORS)]
    if assigned_label:
        upper = assigned_label.upper()
        if upper in MUSCLE_CATALOG:
            info = MUSCLE_CATALOG[upper]
            return {
                "abbr": info["abbr"],
                "name_en": info["name_en"],
                "name_zh": info["name_zh"],
                "color": info["color"],
                "sensor": sensor_name,
                "verified": verified,
                "display_label": f"{info['abbr']} ({sensor_name})" if verified else f"{info['abbr']}? ({sensor_name} - CHECK!)",
            }
        return {
            "abbr": assigned_label,
            "name_en": assigned_label,
            "name_zh": assigned_label,
            "color": color,
            "sensor": sensor_name,
            "verified": verified,
            "display_label": f"{assigned_label} ({sensor_name})" if verified else f"{assigned_label}? ({sensor_name} - CHECK!)",
        }

    short_sensor = sensor_name.replace("Avanti ", "")
    return {
        "abbr": short_sensor,
        "name_en": "Unverified Muscle",
        "name_zh": "未確認肌群",
        "color": color,
        "sensor": sensor_name,
        "verified": False,
        "display_label": f"{short_sensor} [CHECK MUSCLE!]",
    }


def print_sensor_diagnostics_and_reminder(dataset):
    """Prints a diagnostic table of EMG + IMU activity and a muscle verification reminder."""
    print("\n" + "=" * 78)
    print("  SENSOR DIAGNOSTICS & MUSCLE PLACEMENT REMINDER (請確認肌群與感測器對應)")
    print("=" * 78)
    if dataset["header"].get("RecordingDate"):
        print(f"  Recording Date : {dataset['header']['RecordingDate']}")
    if dataset["header"].get("Comments"):
        print(f"  File Comments  : {dataset['header']['Comments']}")
    print(f"  Source File    : {os.path.basename(dataset['filename'])}")
    print("-" * 78)
    print(f"  {'Sensor':<18} | {'Status':<8} | {'EMG Peak':<13} | {'EMG RMS':<12} | {'IMU Activity'}")
    print("-" * 78)

    for s_name, s_data in dataset["sensors"].items():
        emg_list = s_data["emg"]
        if emg_list:
            e = emg_list[0]
            peak_abs = max(abs(e["min"]), abs(e["max"]))
            emg_peak_str = f"{peak_abs:7.4f} {e['unit']}"
            emg_rms_str = f"{e['rms']:7.4f} {e['unit']}"
        else:
            emg_peak_str = "N/A"
            emg_rms_str = "N/A"

        imu_parts = []
        if s_data["acc"]:
            acc_peak = max(max(abs(c["min"]), abs(c["max"])) for c in s_data["acc"].values())
            imu_parts.append(f"ACC≤{acc_peak:.1f}G")
        if s_data["gyro"]:
            gyro_peak = max(max(abs(c["min"]), abs(c["max"])) for c in s_data["gyro"].values())
            imu_parts.append(f"GYRO≤{gyro_peak:.0f}°/s")
        imu_str = ", ".join(imu_parts) if imu_parts else "No IMU"
        status_str = "ACTIVE" if s_data["active"] else "ZERO/OFF"
        print(f"  {s_name:<18} | {status_str:<8} | {emg_peak_str:<13} | {emg_rms_str:<12} | {imu_str}")

    print("-" * 78)
    print("  [!] REMINDER: Check which muscle each sensor was attached to!")
    print("      .hpf files only store hardware IDs (e.g. 'Avanti Sensor 1'), NOT muscle names.")
    print("      Wang (2025) Forearm Reference:")
    for key in FIVE_MUSCLE_ORDER:
        m = MUSCLE_CATALOG[key]
        print(f"        • {m['abbr']:<4} ({m['name_zh']:<6} / {m['name_en']:<27}) -> {m['role']}")
    print("      Tip to verify unknown sensors: lightly tap each sensor (spike in ACC) or do")
    print("      isolated wrist flexion (FCR/FCU), extension (ECRB), pronation (PT), supination (SP).")
    print("=" * 78 + "\n")


def resolve_muscle_mapping(dataset, active_emg_channels, cli_map=None, interactive=True):
    """
    Resolves sensor -> muscle mapping from CLI `--map`, saved `<trial>_muscle_map.json`,
    or an interactive prompt with reminder. Returns (meta_list, mapping_source).
    """
    saved_path = _muscle_map_path(dataset["filename"])
    saved_map = {}
    if os.path.exists(saved_path):
        try:
            with open(saved_path, "r", encoding="utf-8") as f:
                saved_map = json.load(f)
        except Exception:
            saved_map = {}

    if cli_map:
        meta_list = []
        for idx, ch in enumerate(active_emg_channels):
            label = _match_sensor_key(ch["sensor"], cli_map) or ch.get("default_muscle")
            verified = _match_sensor_key(ch["sensor"], cli_map) is not None
            meta_list.append(_build_muscle_meta(ch["sensor"], idx, label, verified))
        return meta_list, "CLI --map"

    if saved_map and not interactive:
        meta_list = []
        for idx, ch in enumerate(active_emg_channels):
            label = _match_sensor_key(ch["sensor"], saved_map) or ch.get("default_muscle")
            verified = _match_sensor_key(ch["sensor"], saved_map) is not None
            meta_list.append(_build_muscle_meta(ch["sensor"], idx, label, verified))
        return meta_list, f"Saved ({os.path.basename(saved_path)})"

    if interactive and sys.stdin.isatty():
        if saved_map:
            print(f"Found saved muscle mapping in '{os.path.basename(saved_path)}': {saved_map}")
            use_saved = input("Use this saved muscle mapping? ([y]/n): ").strip().lower()
            if use_saved in ("", "y", "yes"):
                meta_list = []
                for idx, ch in enumerate(active_emg_channels):
                    label = _match_sensor_key(ch["sensor"], saved_map)
                    meta_list.append(_build_muscle_meta(ch["sensor"], idx, label, label is not None))
                return meta_list, f"Saved ({os.path.basename(saved_path)})"

        ans = input("Do you want to assign muscles to the active sensors now? (y/[n] = remind later): ").strip().lower()
        if ans in ("y", "yes"):
            new_map = {}
            print("Enter muscle code (PT, FCU, FCR, ECRB, SP, or custom name; press Enter to leave unverified):")
            for ch in active_emg_channels:
                default_hint = ch.get("default_muscle") or ""
                prompt = f"  {ch['sensor']} [{default_hint or 'unverified'}]: "
                val = input(prompt).strip()
                if val:
                    new_map[ch["sensor"]] = val
            if new_map:
                try:
                    with open(saved_path, "w", encoding="utf-8") as f:
                        json.dump(new_map, f, indent=2, ensure_ascii=False)
                    print(f"Saved muscle mapping to '{saved_path}'.")
                except Exception:
                    pass
                meta_list = []
                for idx, ch in enumerate(active_emg_channels):
                    label = new_map.get(ch["sensor"])
                    meta_list.append(_build_muscle_meta(ch["sensor"], idx, label, label is not None))
                return meta_list, f"Confirmed ({os.path.basename(saved_path)})"

    # Fallback: preserve CSV default hints as unverified unless confirmed
    meta_list = []
    for idx, ch in enumerate(active_emg_channels):
        label = ch.get("default_muscle")
        meta_list.append(_build_muscle_meta(ch["sensor"], idx, label, False))
    return meta_list, "UNVERIFIED (Check Muscle Placement!)"


# --- MVC CALIBRATION ---
def calculate_mvc_peaks(envelopes):
    """99th percentile MVC peak with small-unit-safe floor (works for V, mV, ADC)."""
    peaks = []
    for env in envelopes:
        if len(env) == 0:
            peaks.append(1.0)
            continue
        peak_val = float(np.percentile(env, 99))
        peaks.append(max(peak_val, 1e-9))
    return peaks


def load_saved_mvc():
    if os.path.exists(MVC_CONFIG_FILE):
        try:
            with open(MVC_CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def calibrate_mvc_cli(filenames, profile_name="default", include_inactive=False):
    """Calculates and saves global MVC peaks from `.hpf` or `.csv` trials."""
    require_analysis_deps()
    if isinstance(filenames, str):
        filenames = [filenames]

    global_peaks = None
    muscles = []
    sources = []

    for fname in filenames:
        if not os.path.exists(fname):
            print(f"Warning: MVC file '{fname}' not found. Skipping.")
            continue
        ds = load_emg_dataset(fname)
        emg_chs = [c for c in ds["channels"] if c["category"] == "emg" and (include_inactive or c["is_active"])]
        if not emg_chs:
            print(f"Warning: No active EMG channels in '{fname}'. Skipping.")
            continue
        envelopes = [process_emg_signal(c["values"], c["effective_fs"]) for c in emg_chs]
        cur_peaks = calculate_mvc_peaks(envelopes)
        if global_peaks is None:
            global_peaks = list(cur_peaks)
            muscles = [c["sensor"] for c in emg_chs]
        else:
            for i in range(min(len(global_peaks), len(cur_peaks))):
                global_peaks[i] = max(global_peaks[i], cur_peaks[i])
        sources.append(os.path.basename(fname))

    if not global_peaks:
        print("Error: No valid MVC files processed.")
        return

    mvc_data = {
        "profile_name": profile_name,
        "source_files": sources,
        "num_channels": len(global_peaks),
        "peaks": global_peaks,
        "muscles": muscles,
    }
    with open(MVC_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(mvc_data, f, indent=4, ensure_ascii=False)
    print(f"MVC Calibration saved to '{MVC_CONFIG_FILE}': {[round(p, 5) for p in global_peaks]}")


# --- PLOTTING ---
def plot_imu_detail_figure(dataset, imu_sensors, base_out, save_fig=False, no_show=False):
    """Generates a detailed 3-axis ACC + GYRO figure for all active IMU sensors."""
    n_sensors = len(imu_sensors)
    if n_sensors == 0:
        return

    fig, axes = plt.subplots(n_sensors, 2, figsize=(15, max(3.2 * n_sensors, 4.5)), sharex=True)
    if n_sensors == 1:
        axes = np.array([axes])

    fig.suptitle(
        f"3-Axis IMU Signals (ACC & GYRO): {os.path.basename(dataset['filename'])}",
        fontsize=13,
        fontweight="bold",
    )

    axis_colors = {"X": "#1f77b4", "Y": "#ff7f0e", "Z": "#2ca02c"}
    for row_idx, s_name in enumerate(imu_sensors):
        s_data = dataset["sensors"][s_name]
        ax_acc = axes[row_idx, 0]
        ax_gyro = axes[row_idx, 1]

        for ax_key in ("X", "Y", "Z"):
            if ax_key in s_data["acc"]:
                ch = s_data["acc"][ax_key]
                ax_acc.plot(ch["time_ms"], ch["values"], color=axis_colors[ax_key], linewidth=1.0, alpha=0.85, label=f"ACC {ax_key}")
        ax_acc.set_title(f"{s_name} — Acceleration (G)", fontsize=10.5, fontweight="bold")
        ax_acc.set_ylabel("G")
        ax_acc.grid(True, linestyle="--", alpha=0.45)
        ax_acc.legend(loc="upper right", fontsize=8)

        for ax_key in ("X", "Y", "Z"):
            if ax_key in s_data["gyro"]:
                ch = s_data["gyro"][ax_key]
                ax_gyro.plot(ch["time_ms"], ch["values"], color=axis_colors[ax_key], linewidth=1.0, alpha=0.85, label=f"GYRO {ax_key}")
        ax_gyro.set_title(f"{s_name} — Angular Velocity (deg/s)", fontsize=10.5, fontweight="bold")
        ax_gyro.set_ylabel("deg/s")
        ax_gyro.grid(True, linestyle="--", alpha=0.45)
        ax_gyro.legend(loc="upper right", fontsize=8)

    axes[-1, 0].set_xlabel("Time (ms)")
    axes[-1, 1].set_xlabel("Time (ms)")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_fig:
        out_imu = base_out + "_imu_axes_v3.png"
        fig.savefig(out_imu, dpi=300)
        print(f"IMU 3-axis figure saved to: {out_imu}")

    if no_show:
        plt.close(fig)


def plot_emg_imu_overlay_figure(
    dataset,
    emg_channels,
    display_curves,
    muscle_meta,
    metric_unit,
    base_out,
    save_fig=False,
    no_show=False,
):
    """
    Overlays EMG linear envelope alongside IMU |ACC| and |GYRO| on the same axes
    (one shared-time subplot per sensor) for direct timing comparison.
    """
    n_rows = len(emg_channels)
    if n_rows == 0:
        return

    fig, axes = plt.subplots(n_rows, 1, figsize=(15, max(3.6 * n_rows, 4.8)), sharex=True)
    if n_rows == 1:
        axes = [axes]

    fig.suptitle(
        f"EMG + IMU Same-Graph Overlay: {os.path.basename(dataset['filename'])}",
        fontsize=13,
        fontweight="bold",
    )

    trigger_times = dataset.get("trigger_times", [])
    acc_color = "#111111"
    gyro_color = "#008b8b"

    for idx, ch in enumerate(emg_channels):
        ax_emg = axes[idx]
        m = muscle_meta[idx]
        s_name = ch["sensor"]
        s_data = dataset["sensors"].get(s_name, {"acc": {}, "gyro": {}})

        line_emg, = ax_emg.plot(
            ch["time_ms"],
            display_curves[idx],
            color=m["color"],
            linewidth=2.1,
            label=f"EMG Envelope ({metric_unit})",
        )
        ax_emg.fill_between(ch["time_ms"], 0.0, display_curves[idx], color=m["color"], alpha=0.12)
        ax_emg.set_ylabel(f"EMG ({metric_unit})", color=m["color"], fontweight="bold")
        ax_emg.tick_params(axis="y", labelcolor=m["color"])
        ax_emg.set_ylim(bottom=0.0)
        ax_emg.grid(True, linestyle="--", alpha=0.45)

        for trig_t in trigger_times:
            ax_emg.axvline(x=trig_t, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.75)

        handles = [line_emg]
        acc_t, acc_mag, gyro_t, gyro_mag = compute_imu_resultants(s_data)

        if acc_t is not None:
            ax_acc = ax_emg.twinx()
            line_acc, = ax_acc.plot(
                acc_t,
                acc_mag,
                color=acc_color,
                linestyle="--",
                linewidth=1.4,
                alpha=0.85,
                label="|ACC| (G)",
            )
            ax_acc.set_ylabel("|ACC| (G)", color=acc_color)
            ax_acc.tick_params(axis="y", labelcolor=acc_color)
            ax_acc.set_ylim(bottom=0.0)
            handles.append(line_acc)

        if gyro_t is not None:
            ax_gyro = ax_emg.twinx()
            if acc_t is not None:
                ax_gyro.spines["right"].set_position(("outward", 56))
            line_gyro, = ax_gyro.plot(
                gyro_t,
                gyro_mag,
                color=gyro_color,
                linestyle="-.",
                linewidth=1.35,
                alpha=0.85,
                label="|GYRO| (deg/s)",
            )
            ax_gyro.set_ylabel("|GYRO| (deg/s)", color=gyro_color)
            ax_gyro.tick_params(axis="y", labelcolor=gyro_color)
            ax_gyro.set_ylim(bottom=0.0)
            handles.append(line_gyro)

        ax_emg.set_title(m["display_label"], fontsize=11, fontweight="bold")
        labels = [h.get_label() for h in handles]
        ax_emg.legend(handles, labels, loc="upper right", fontsize=8.5, framealpha=0.92, ncol=len(handles))

    axes[-1].set_xlabel("Time (ms)")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_fig:
        out_overlay = base_out + "_emg_imu_overlay_v3.png"
        fig.savefig(out_overlay, dpi=300)
        print(f"EMG + IMU overlay figure saved to: {out_overlay}")

    if no_show:
        plt.close(fig)


def plot_emg_v3(
    filename,
    mvc_file=None,
    save_fig=False,
    trigger_col=None,
    no_show=False,
    cli_map=None,
    interactive=True,
    include_inactive=False,
    imu_detail=False,
    show_overlay=True,
):
    """Main processing and visualization pipeline for `.hpf` and `.csv` EMG + IMU files."""
    require_analysis_deps()
    print(f"Reading {filename}...")
    dataset = load_emg_dataset(filename, explicit_trigger_idx=trigger_col)

    print_sensor_diagnostics_and_reminder(dataset)

    emg_channels = [
        c for c in dataset["channels"]
        if c["category"] == "emg" and (include_inactive or c["is_active"])
    ]
    if not emg_channels:
        raise ValueError("No active EMG channels found to plot (use `--include-inactive` to force plotting zero channels).")

    imu_sensors = [
        s_name for s_name, s_data in dataset["sensors"].items()
        if (s_data["acc"] or s_data["gyro"]) and (include_inactive or s_data["active"])
    ]

    muscle_meta, map_source = resolve_muscle_mapping(
        dataset, emg_channels, cli_map=cli_map, interactive=interactive
    )
    all_verified = all(m["verified"] for m in muscle_meta)

    # Process EMG channels
    envelopes = [process_emg_signal(ch["values"], ch["effective_fs"]) for ch in emg_channels]
    emg_unit = emg_channels[0]["unit"] or "Units"

    # Handle MVC Normalization
    mvc_source_info = f"Not normalized ({emg_unit} Envelope)"
    mvc_values = None
    is_mvc_normalized = False

    if mvc_file:
        mvc_ds = load_emg_dataset(mvc_file, explicit_trigger_idx=trigger_col)
        mvc_chs = [c for c in mvc_ds["channels"] if c["category"] == "emg" and (include_inactive or c["is_active"])]
        mvc_envs = [process_emg_signal(c["values"], c["effective_fs"]) for c in mvc_chs]
        mvc_values = calculate_mvc_peaks(mvc_envs)
        mvc_source_info = f"Normalized to MVC: {os.path.basename(mvc_file)}"
        is_mvc_normalized = True
    else:
        saved_mvc = load_saved_mvc()
        if saved_mvc and "peaks" in saved_mvc and len(saved_mvc["peaks"]) >= len(emg_channels):
            mvc_values = saved_mvc["peaks"][: len(emg_channels)]
            mvc_source_info = f"Normalized to saved MVC: '{saved_mvc.get('profile_name', 'Default')}'"
            is_mvc_normalized = True

    display_curves = []
    peak_metrics = []
    mean_metrics = []
    metric_unit = "%MVC" if is_mvc_normalized else emg_unit

    for i, env in enumerate(envelopes):
        if is_mvc_normalized and mvc_values and i < len(mvc_values) and mvc_values[i] > 0:
            norm = (env / mvc_values[i]) * 100.0
            display_curves.append(norm)
            peak_metrics.append(float(np.max(norm)))
            mean_metrics.append(float(np.mean(norm)))
        else:
            display_curves.append(env)
            peak_metrics.append(float(np.max(env)))
            mean_metrics.append(float(np.mean(env)))

    # Console Summary
    print("=" * 70)
    print("  EMG + IMU ANALYSIS SUMMARY (v3)")
    print("=" * 70)
    if not all_verified:
        print("  [!] WARNING: Some muscle labels are UNVERIFIED! Double-check sensor placement.")
    for i, ch in enumerate(emg_channels):
        m = muscle_meta[i]
        print(f"  [{m['display_label']:<36}] Peak={peak_metrics[i]:8.3f} {metric_unit} | Mean={mean_metrics[i]:8.3f} {metric_unit}")
    print("=" * 70 + "\n")

    # Build Figure Layout (4 rows when IMU present, 3 rows when EMG-only)
    has_imu = len(imu_sensors) > 0
    if has_imu:
        fig = plt.figure(figsize=(15, 12))
        gs = fig.add_gridspec(4, 3, height_ratios=[1.1, 1.1, 0.95, 1.0])
        ax_raw = fig.add_subplot(gs[0, :])
        ax_env = fig.add_subplot(gs[1, :], sharex=ax_raw)
        ax_acc = fig.add_subplot(gs[2, :2], sharex=ax_raw)
        ax_gyro = fig.add_subplot(gs[2, 2], sharex=ax_raw)
        ax_bar = fig.add_subplot(gs[3, :2])
        ax_info = fig.add_subplot(gs[3, 2])
    else:
        fig = plt.figure(figsize=(14, 9))
        gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1.2, 0.95])
        ax_raw = fig.add_subplot(gs[0, :])
        ax_env = fig.add_subplot(gs[1, :], sharex=ax_raw)
        ax_bar = fig.add_subplot(gs[2, :2])
        ax_info = fig.add_subplot(gs[2, 2])
    ax_info.axis("off")

    trigger_times = dataset.get("trigger_times", [])

    # 1. Raw EMG Panel
    for i, ch in enumerate(emg_channels):
        m = muscle_meta[i]
        ax_raw.plot(ch["time_ms"], ch["values"], color=m["color"], alpha=0.7, linewidth=0.9, label=m["display_label"])
    for trig_t in trigger_times:
        ax_raw.axvline(x=trig_t, color="#d62728", linestyle="--", linewidth=1.3, alpha=0.8)

    fs_est = emg_channels[0]["effective_fs"]
    ax_raw.set_title(f"Raw EMG Signals: {os.path.basename(filename)} (Fs ~ {fs_est:.1f} Hz)", fontsize=12, fontweight="bold")
    ax_raw.set_ylabel(f"Raw EMG ({emg_unit})")
    ax_raw.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax_raw.grid(True, linestyle="--", alpha=0.45)

    if not all_verified:
        ax_raw.text(
            0.01,
            0.94,
            "[!] REMINDER: Check which muscle each sensor is on! (Pass --map S1=...,S2=... to confirm)",
            transform=ax_raw.transAxes,
            fontsize=9,
            fontweight="bold",
            color="#664d03",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff3cd", edgecolor="#ffecb5", alpha=0.95),
        )

    # 2. Processed EMG Envelope Panel
    for i, ch in enumerate(emg_channels):
        m = muscle_meta[i]
        ax_env.plot(ch["time_ms"], display_curves[i], color=m["color"], linewidth=1.8, label=f"{m['abbr']} Envelope")
    for trig_t in trigger_times:
        ax_env.axvline(x=trig_t, color="#d62728", linestyle="--", linewidth=1.3, alpha=0.8)

    ax_env.set_title(f"Processed Linear Envelope (20–450 Hz Bandpass + Rectified + 6 Hz Lowpass) | {mvc_source_info}", fontsize=11, fontweight="bold")
    ax_env.set_ylabel("% MVC Activation" if is_mvc_normalized else f"Envelope ({emg_unit})")
    if not has_imu:
        ax_env.set_xlabel("Time (ms)")
    ax_env.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax_env.grid(True, linestyle="--", alpha=0.45)

    # 3. IMU Panels (Resultant |ACC| and |GYRO| per active sensor)
    if has_imu:
        for idx, s_name in enumerate(imu_sensors):
            s_color = FALLBACK_COLORS[idx % len(FALLBACK_COLORS)]
            acc_t, acc_mag, gyro_t, gyro_mag = compute_imu_resultants(dataset["sensors"][s_name])
            short_s = s_name.replace("Avanti ", "")
            if acc_t is not None:
                ax_acc.plot(acc_t, acc_mag, color=s_color, linewidth=1.2, alpha=0.85, label=f"{short_s} |ACC|")
            if gyro_t is not None:
                ax_gyro.plot(gyro_t, gyro_mag, color=s_color, linewidth=1.2, alpha=0.85, label=f"{short_s} |GYRO|")

        ax_acc.set_title("IMU Resultant Acceleration |ACC| (Swing / Impact Timing)", fontsize=10.5, fontweight="bold")
        ax_acc.set_ylabel("|ACC| (G)")
        ax_acc.set_xlabel("Time (ms)")
        ax_acc.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax_acc.grid(True, linestyle="--", alpha=0.45)

        ax_gyro.set_title("IMU Resultant Angular Velocity |GYRO|", fontsize=10.5, fontweight="bold")
        ax_gyro.set_ylabel("|GYRO| (deg/s)")
        ax_gyro.set_xlabel("Time (ms)")
        ax_gyro.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax_gyro.grid(True, linestyle="--", alpha=0.45)

    # 4. Peak & Mean EMG Bar Chart
    x_idx = np.arange(len(emg_channels))
    bw = 0.35
    bar_colors = [m["color"] for m in muscle_meta]
    ax_bar.bar(x_idx - bw / 2, peak_metrics, bw, label="Peak", color=bar_colors, alpha=0.9)
    ax_bar.bar(x_idx + bw / 2, mean_metrics, bw, label="Mean", color=bar_colors, alpha=0.45, hatch="//")
    ax_bar.set_xticks(x_idx)
    ax_bar.set_xticklabels(
        [f"{m['abbr']}\n({m['name_zh']})" if m["verified"] else f"{m['abbr']}\n[CHECK!]" for m in muscle_meta],
        fontsize=8.5,
    )
    ax_bar.set_ylabel(f"Activation ({metric_unit})")
    ax_bar.set_title("EMG Activation Comparison", fontsize=11, fontweight="bold")
    ax_bar.legend(loc="upper right", fontsize=8)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.45)

    # 5. Summary & Muscle Check Card
    t0 = float(emg_channels[0]["time_ms"][0])
    t1 = float(emg_channels[0]["time_ms"][-1])
    rec_date = dataset["header"].get("RecordingDate", "N/A")
    short_map_src = "UNVERIFIED (Check!)" if not all_verified and "UNVERIFIED" in map_source else map_source[:20]
    info_lines = [
        f"EMG + IMU Summary (v3)",
        f"------------------------",
        f"• File: {os.path.basename(filename)[:20]}",
        f"• {dataset['source_type'].upper()} | EMG ~ {fs_est:.1f} Hz",
        f"• Date: {rec_date[:19]}",
        f"• EMG: {len(emg_channels)} | IMU: {len(imu_sensors)} | {(t1 - t0) / 1000.0:.2f}s",
        f"• MVC: {'Calibrated' if is_mvc_normalized else 'Uncalibrated'}",
        f"• Map: {short_map_src}",
        f"Sensor Checklist:",
    ]
    for m in muscle_meta:
        mark = "OK" if m["verified"] else "?"
        info_lines.append(f" [{mark}] {m['sensor'].replace('Avanti ', '')} -> {m['abbr']}")

    card_bg = "#f4f4f4" if all_verified else "#fff8e1"
    card_edge = "#cccccc" if all_verified else "#f0ad4e"
    ax_info.text(
        0.02,
        0.98,
        "\n".join(info_lines),
        transform=ax_info.transAxes,
        verticalalignment="top",
        fontsize=8.0,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=card_bg, edgecolor=card_edge),
    )

    plt.tight_layout()
    base_out = os.path.splitext(filename)[0]
    if save_fig:
        out_img = base_out + "_analysis_v3.png"
        fig.savefig(out_img, dpi=300)
        print(f"Figure saved to: {out_img}")

    if imu_detail and has_imu:
        plot_imu_detail_figure(dataset, imu_sensors, base_out, save_fig=save_fig, no_show=no_show)

    if show_overlay and has_imu:
        plot_emg_imu_overlay_figure(
            dataset,
            emg_channels,
            display_curves,
            muscle_meta,
            metric_unit,
            base_out,
            save_fig=save_fig,
            no_show=no_show,
        )

    if not no_show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Wang (2025) Forearm EMG + IMU Analysis Tool v3 (Supports .hpf & .csv)"
    )
    parser.add_argument("filename", nargs="*", help="Input .hpf or .csv file(s)")
    parser.add_argument("--mvc", nargs="+", help="MVC reference .hpf or .csv file(s)")
    parser.add_argument("--calibrate-mvc", action="store_true", help="Calculate & save global MVC profile")
    parser.add_argument("--trigger", type=int, default=None, help="0-indexed trigger column (CSV only)")
    parser.add_argument("--map", nargs="+", help="Sensor-to-muscle map, e.g. --map S1=FCR S2=FCU S3=ECRB")
    parser.add_argument("--no-prompt", action="store_true", help="Skip interactive muscle assignment prompt")
    parser.add_argument("--include-inactive", action="store_true", help="Include zero/inactive sensors in plots")
    parser.add_argument("--imu-detail", action="store_true", help="Also plot/save full 3-axis ACC & GYRO figure")
    parser.add_argument("--no-overlay", action="store_true", help="Skip the EMG + IMU same-graph overlay figure")
    parser.add_argument("--export-csv", action="store_true", help="Export parsed HPF/CSV channels to *_exported.csv")
    parser.add_argument("--inspect", action="store_true", help="Print sensor/IMU diagnostics & muscle reminder only")
    parser.add_argument("--save", action="store_true", help="Save high-resolution PNG figure(s) (300 DPI)")
    parser.add_argument("--no-show", action="store_true", help="Headless mode (do not open GUI window)")
    args = parser.parse_args()

    files = args.filename
    if args.calibrate_mvc:
        if not files:
            print("Specify MVC file(s) with: python plot_emg_v3.py --calibrate-mvc <file1> <file2> ...")
            sys.exit(1)
        calibrate_mvc_cli(files, include_inactive=args.include_inactive)
        return

    target_file = files[0] if files else None
    if not target_file:
        print("=" * 65)
        print("  Wang (2025) EMG + IMU Analysis Tool (v3 - HPF & CSV)")
        print("=" * 65)
        data_files = sorted(
            f for f in os.listdir(".") if f.lower().endswith((".hpf", ".csv"))
        )
        if not data_files:
            print("No .hpf or .csv files found in the current directory.")
            sys.exit(1)

        print("\nAvailable Data Files:")
        for idx, fname in enumerate(data_files):
            print(f"  [{idx:2d}] {fname}")
        choice = input("\nEnter file number or path (default: 0): ").strip()
        if choice == "":
            target_file = data_files[0]
        else:
            try:
                target_file = data_files[int(choice)]
            except (ValueError, IndexError):
                target_file = choice

    if args.inspect or args.export_csv:
        ds = load_emg_dataset(target_file, explicit_trigger_idx=args.trigger)
        print_sensor_diagnostics_and_reminder(ds)
        if args.export_csv:
            export_dataset_to_csv(ds)
        if not args.save and not args.imu_detail:
            return

    mvc_ref = None
    if args.mvc:
        if len(args.mvc) == 1:
            mvc_ref = args.mvc[0]
        else:
            calibrate_mvc_cli(args.mvc, profile_name="cli_combined", include_inactive=args.include_inactive)

    cli_map = _parse_cli_map(args.map)
    plot_emg_v3(
        target_file,
        mvc_file=mvc_ref,
        save_fig=args.save,
        trigger_col=args.trigger,
        no_show=args.no_show,
        cli_map=cli_map,
        interactive=not args.no_prompt,
        include_inactive=args.include_inactive,
        imu_detail=args.imu_detail,
        show_overlay=not args.no_overlay,
    )


if __name__ == "__main__":
    main()
