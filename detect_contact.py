"""
detect_contact.py
Ball-Racket Contact Point Detection using Forearm IMU (ACC & GYRO).

Isolates impulsive ball-racket contact shocks from low-frequency gravity and
arm-swing motion using zero-phase high-pass filtering on 3-axis ACC and GYRO
across active sensors, then detects contact timestamps via robust z-score
peak detection.
"""

import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from plot_emg_v3 import load_emg_dataset

# Ensure UTF-8 output in Windows command prompt / PowerShell
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def highpass_3axis(arr_3xn, fs, cutoff_hz=15.0, order=4):
    """Apply zero-phase Butterworth high-pass filter to each axis of a 3xN array."""
    nyq = 0.5 * fs
    if cutoff_hz <= 0 or cutoff_hz >= nyq:
        return arr_3xn - np.median(arr_3xn, axis=1, keepdims=True)
    b, a = butter(order, cutoff_hz / nyq, btype="high")
    return np.vstack([filtfilt(b, a, arr_3xn[i]) for i in range(arr_3xn.shape[0])])


def robust_zscore(x):
    """Compute MAD-based robust z-score (1.4826 * MAD = std-equivalent for normal noise)."""
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 + 1e-9
    return np.maximum(0.0, (x - med) / mad)


def extract_imu_impact_signals(dataset, hp_cutoff=15.0, sensors=None):
    """
    Extract aligned high-pass |ACC| and |GYRO| magnitudes across active IMU sensors.
    Returns a dict with time_s, fs, acc_hp_mean, gyro_hp_mean, acc_raw_max, gyro_raw_max,
    z_acc, z_gyro, z_fused, and used_sensors.
    """
    imu_sensors = dataset["sensors"]
    selected = sorted(imu_sensors.keys()) if not sensors else sensors

    acc_hp_list = []
    gyro_hp_list = []
    acc_raw_list = []
    gyro_raw_list = []
    used_sensors = []
    t_ref = None
    fs_ref = None

    for s_name in selected:
        if s_name not in imu_sensors:
            continue
        axes = imu_sensors[s_name]
        acc_chs = [axes["acc"][k] for k in ("X", "Y", "Z") if k in axes["acc"]]
        gyro_chs = [axes["gyro"][k] for k in ("X", "Y", "Z") if k in axes["gyro"]]
        if len(acc_chs) < 3 or len(gyro_chs) < 3:
            continue

        n = min(min(len(c["values"]) for c in acc_chs), min(len(c["values"]) for c in gyro_chs))
        if n < 32:
            continue

        t_s = np.asarray(acc_chs[0]["time_ms"][:n], dtype=float) / 1000.0
        dt = float(np.median(np.diff(t_s)))
        if dt <= 0:
            continue
        fs = 1.0 / dt

        acc = np.vstack([np.asarray(c["values"][:n], dtype=float) for c in acc_chs])
        gyro = np.vstack([np.asarray(c["values"][:n], dtype=float) for c in gyro_chs])

        acc_raw_mag = np.linalg.norm(acc, axis=0)
        gyro_raw_mag = np.linalg.norm(gyro, axis=0)
        acc_hp_mag = np.linalg.norm(highpass_3axis(acc, fs, hp_cutoff), axis=0)
        gyro_hp_mag = np.linalg.norm(highpass_3axis(gyro, fs, hp_cutoff), axis=0)

        if t_ref is None:
            t_ref = t_s
            fs_ref = fs

        m = min(len(t_ref), len(acc_hp_mag))
        t_ref = t_ref[:m]
        acc_hp_list = [a[:m] for a in acc_hp_list] + [acc_hp_mag[:m]]
        gyro_hp_list = [g[:m] for g in gyro_hp_list] + [gyro_hp_mag[:m]]
        acc_raw_list = [a[:m] for a in acc_raw_list] + [acc_raw_mag[:m]]
        gyro_raw_list = [g[:m] for g in gyro_raw_list] + [gyro_raw_mag[:m]]
        used_sensors.append(s_name)

    if not used_sensors:
        raise ValueError("No complete 3-axis ACC + GYRO sensors found in dataset.")

    acc_hp_mean = np.mean(acc_hp_list, axis=0)
    gyro_hp_mean = np.mean(gyro_hp_list, axis=0)
    acc_raw_max = np.max(acc_raw_list, axis=0)
    gyro_raw_max = np.max(gyro_raw_list, axis=0)

    z_acc = robust_zscore(acc_hp_mean)
    z_gyro = robust_zscore(gyro_hp_mean)
    z_fused = np.sqrt(0.5 * (z_acc ** 2) + 0.5 * (z_gyro ** 2))

    return {
        "time_s": t_ref,
        "fs": fs_ref,
        "acc_hp_mean": acc_hp_mean,
        "gyro_hp_mean": gyro_hp_mean,
        "acc_raw_max": acc_raw_max,
        "gyro_raw_max": gyro_raw_max,
        "z_acc": z_acc,
        "z_gyro": z_gyro,
        "z_fused": z_fused,
        "used_sensors": used_sensors,
    }


def detect_contacts(sig_dict, mode="fused", z_thresh=12.0, min_interval_s=0.20, prominence=5.0, min_shock_ratio=0.0):
    """Detect ball-racket contact peak indices and build contact event records."""
    if mode == "acc":
        score = sig_dict["z_acc"]
    elif mode == "gyro":
        score = sig_dict["z_gyro"]
    else:
        score = sig_dict["z_fused"]

    min_dist = max(1, int(round(min_interval_s * sig_dict["fs"])))
    peaks, _ = find_peaks(
        score,
        height=z_thresh,
        prominence=prominence,
        distance=min_dist,
    )

    t = sig_dict["time_s"]
    gyro_raw = sig_dict["gyro_raw_max"]
    win = max(1, int(round(0.035 * sig_dict["fs"])))  # ~35 ms window around peak
    events = []
    kept_idx = []
    for idx in peaks:
        lo = max(0, idx - win)
        hi = min(len(gyro_raw), idx + win + 1)
        local_gyro = float(np.max(gyro_raw[lo:hi]))
        acc_hp_val = float(sig_dict["acc_hp_mean"][idx])
        shock_ratio = (acc_hp_val / max(local_gyro, 1.0)) * 1000.0
        if min_shock_ratio > 0 and shock_ratio < min_shock_ratio:
            continue

        dt_prev = float(t[idx] - t[kept_idx[-1]]) if kept_idx else None
        kept_idx.append(idx)
        events.append(
            {
                "contact_idx": len(kept_idx),
                "sample_idx": int(idx),
                "time_s": float(t[idx]),
                "interval_s": dt_prev,
                "acc_hp_g": acc_hp_val,
                "gyro_hp_dps": float(sig_dict["gyro_hp_mean"][idx]),
                "acc_raw_g": float(sig_dict["acc_raw_max"][idx]),
                "gyro_raw_dps": local_gyro,
                "shock_ratio": shock_ratio,
                "z_acc": float(sig_dict["z_acc"][idx]),
                "z_gyro": float(sig_dict["z_gyro"][idx]),
                "z_fused": float(sig_dict["z_fused"][idx]),
                "score": float(score[idx]),
            }
        )
    return events, score


def export_contacts_csv(events, out_csv):
    """Save detected contact events to a CSV file."""
    fieldnames = [
        "contact_idx",
        "time_s",
        "interval_s",
        "acc_hp_g",
        "gyro_hp_dps",
        "acc_raw_g",
        "gyro_raw_dps",
        "shock_ratio",
        "z_acc",
        "z_gyro",
        "z_fused",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ev in events:
            row = {k: (f"{ev[k]:.4f}" if isinstance(ev[k], float) else ("" if ev[k] is None else ev[k])) for k in fieldnames}
            writer.writerow(row)


def plot_contacts(filename, sig_dict, events, score, mode, z_thresh, save_fig=False, no_show=False):
    """Plot high-pass ACC, high-pass GYRO, fused score, and raw IMU with contact markers."""
    t = sig_dict["time_s"]
    c_times = [ev["time_s"] for ev in events]

    fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True)
    fig.suptitle(
        f"Ball Contact Detection ({mode.upper()}, N={len(events)}): {os.path.basename(filename)}",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: High-pass ACC
    ax = axes[0]
    ax.plot(t, sig_dict["acc_hp_mean"], color="#1f77b4", linewidth=0.9, label="|ACC_hp| mean (G)")
    if c_times:
        ax.scatter(c_times, [ev["acc_hp_g"] for ev in events], color="#d62728", s=36, zorder=5, label="Contact")
    ax.set_ylabel("|ACC_hp| (G)")
    ax.set_title("High-Pass Filtered Acceleration (Removes Gravity & Arm Swing)", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8)

    # Panel 2: High-pass GYRO
    ax = axes[1]
    ax.plot(t, sig_dict["gyro_hp_mean"], color="#2ca02c", linewidth=0.9, label="|GYRO_hp| mean (deg/s)")
    if c_times:
        ax.scatter(c_times, [ev["gyro_hp_dps"] for ev in events], color="#d62728", s=36, zorder=5, label="Contact")
    ax.set_ylabel("|GYRO_hp| (°/s)")
    ax.set_title("High-Pass Filtered Angular Velocity (Removes Smooth Rotation)", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8)

    # Panel 3: Detection Score (Robust Z)
    ax = axes[2]
    ax.plot(t, score, color="#9467bd", linewidth=1.0, label=f"Detection Score (Z_{mode})")
    ax.axhline(z_thresh, color="#ff7f0e", linestyle="--", linewidth=1.2, label=f"Threshold (Z={z_thresh:.1f})")
    if c_times:
        ax.scatter(c_times, [ev["score"] for ev in events], color="#d62728", s=40, zorder=5)
        for ev in events:
            ax.annotate(
                str(ev["contact_idx"]),
                (ev["time_s"], ev["score"]),
                textcoords="offset points",
                xytext=(0, 5),
                ha="center",
                fontsize=7,
                color="#d62728",
            )
    ax.set_ylabel("Robust Z-Score")
    ax.set_title("Impact Detection Score (Peaks Above Threshold = Contact Points)", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8)

    # Panel 4: Raw |ACC| & |GYRO| for context
    ax = axes[3]
    ax.plot(t, sig_dict["acc_raw_max"], color="#1f77b4", linewidth=0.8, alpha=0.75, label="Raw |ACC| max (G)")
    ax2 = ax.twinx()
    ax2.plot(t, sig_dict["gyro_raw_max"], color="#ff7f0e", linewidth=0.8, alpha=0.6, label="Raw |GYRO| max (°/s)")
    for ct in c_times:
        ax.axvline(ct, color="#d62728", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_ylabel("Raw |ACC| (G)", color="#1f77b4")
    ax2.set_ylabel("Raw |GYRO| (°/s)", color="#ff7f0e")
    ax.set_xlabel("Time (s)")
    ax.set_title("Raw IMU Context with Detected Contact Lines", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_fig:
        out_png = os.path.splitext(filename)[0] + "_contacts.png"
        plt.savefig(out_png, dpi=300)
        print(f"Contact plot saved to: {out_png}")

    if not no_show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Detect ball-racket contact points from forearm IMU (.hpf / .csv)"
    )
    parser.add_argument("filename", help="Input .hpf or .csv file")
    parser.add_argument("--sensor", nargs="+", default=None, help="Sensor(s) to use, e.g. --sensor 1 2 or 'Avanti Sensor 1' (default: all 4)")
    parser.add_argument("--mode", choices=["fused", "acc", "gyro"], default="fused", help="Detection signal (default: fused)")
    parser.add_argument("--hp-cutoff", type=float, default=15.0, help="High-pass cutoff Hz (default: 15.0)")
    parser.add_argument("--threshold", type=float, default=12.0, help="Robust Z-score threshold (default: 12.0)")
    parser.add_argument("--prominence", type=float, default=5.0, help="Minimum peak prominence in Z-score (default: 5.0)")
    parser.add_argument("--min-interval", type=float, default=0.20, help="Minimum seconds between contacts (default: 0.20)")
    parser.add_argument("--min-shock-ratio", type=float, default=0.0, help="Min |ACC_hp|/|GYRO_raw|*1000 to reject empty swings (default: 0=off)")
    parser.add_argument("--export-csv", action="store_true", help="Save detected contacts to *_contacts.csv")
    parser.add_argument("--save", action="store_true", help="Save diagnostic plot to *_contacts.png")
    parser.add_argument("--no-show", action="store_true", help="Headless mode (do not open plot window)")
    args = parser.parse_args()

    dataset = load_emg_dataset(args.filename)
    selected_sensors = None
    if args.sensor:
        available = sorted(dataset["sensors"].keys())
        selected_sensors = []
        for token in args.sensor:
            if token.lower() == "all":
                selected_sensors = None
                break
            if token.isdigit():
                match = [s for s in available if s.endswith(f" {token}") or s == token]
                selected_sensors.extend(match)
            else:
                match = [s for s in available if token.lower() in s.lower()]
                selected_sensors.extend(match)
        if selected_sensors is not None and not selected_sensors:
            raise ValueError(f"No matching sensors for {args.sensor}. Available: {available}")

    sig_dict = extract_imu_impact_signals(dataset, hp_cutoff=args.hp_cutoff, sensors=selected_sensors)
    events, score = detect_contacts(
        sig_dict,
        mode=args.mode,
        z_thresh=args.threshold,
        min_interval_s=args.min_interval,
        prominence=args.prominence,
        min_shock_ratio=args.min_shock_ratio,
    )

    print("=" * 96)
    print(f"  CONTACT POINT DETECTION ({args.mode.upper()}) — {os.path.basename(args.filename)}")
    print("=" * 96)
    print(f"  Sensors used : {', '.join(sig_dict['used_sensors'])} (fs = {sig_dict['fs']:.1f} Hz)")
    print(f"  Filter / Thr : HP={args.hp_cutoff:.1f} Hz | Z>={args.threshold:.1f} | shock_ratio>={args.min_shock_ratio:.1f} | min_dt={args.min_interval:.2f} s")
    print(f"  Contacts     : {len(events)} detected")
    if len(events) > 1:
        intervals = [ev["interval_s"] for ev in events[1:]]
        print(f"  Intervals    : median={np.median(intervals):.3f} s | min={np.min(intervals):.3f} s | max={np.max(intervals):.3f} s")
    print("-" * 96)
    print("  #   | Time (s) | dt (s) | |ACC_hp| (G) | |GYRO_hp| (°/s) | ShockRatio | Z_acc | Z_gyro | Z_fused")
    print("-" * 96)
    for ev in events:
        dt_str = f"{ev['interval_s']:6.3f}" if ev["interval_s"] is not None else "   -  "
        print(
            f"  {ev['contact_idx']:3d} | {ev['time_s']:8.3f} | {dt_str} | "
            f"{ev['acc_hp_g']:12.3f} | {ev['gyro_hp_dps']:15.2f} | "
            f"{ev['shock_ratio']:10.2f} | {ev['z_acc']:5.1f} | {ev['z_gyro']:6.1f} | {ev['z_fused']:7.1f}"
        )
    print("=" * 96)

    if args.export_csv:
        out_csv = os.path.splitext(args.filename)[0] + "_contacts.csv"
        export_contacts_csv(events, out_csv)
        print(f"Contacts CSV saved to: {out_csv}")

    if args.save or not args.no_show:
        plot_contacts(
            args.filename,
            sig_dict,
            events,
            score,
            args.mode,
            args.threshold,
            save_fig=args.save,
            no_show=args.no_show,
        )


if __name__ == "__main__":
    main()
