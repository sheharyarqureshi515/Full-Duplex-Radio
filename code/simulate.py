"""ESE 342 | DSB-SC modulation, receiver tests and reciprocal link budget.

Run from the package root with python code/simulate.py. All ten figures,
six data tables, four 16 kHz WAV files and the JSON summary go to rerun/synthetic.
"""

from pathlib import Path
import csv
import json
import numpy as np
from scipy import signal
from scipy.io.wavfile import write
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import radio_model as model
from radio_model import FS, FA, B, IF, t, mask, pi, a, b, refa, refb, bp, snr, channel, recover

ROOT = Path(__file__).resolve().parents[1] / "rerun" / "synthetic"
F = ROOT / "figures"


def save(name):
    plt.tight_layout()
    plt.savefig(F / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close()


def main():
    F.mkdir(exist_ok=True, parents=True)
    model.rng = np.random.default_rng(342)
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.22, "font.family": "DejaVu Sans"
    })

    # A 1 kHz tone at a 50 kHz real intermediate frequency.
    mt = np.cos(2 * pi * 1000 * t)
    st = mt * np.cos(2 * pi * IF * t)
    ix = t < 0.002
    plt.figure(figsize=(7.3, 3.1))
    plt.plot(t[ix] * 1000.0, st[ix], label='DSB-SC at 50 kHz IF', lw=0.75)
    plt.plot(t[ix] * 1000.0, mt[ix], label='1 kHz message', lw=1.8)
    plt.xlabel('Time (ms)')
    plt.ylabel('Normalized amplitude')
    plt.legend(loc='upper right')
    save('01_modulation')
    seg = st[:100000]
    freq = np.fft.rfftfreq(len(seg), 1 / FS)
    amp = 2 * np.abs(np.fft.rfft(seg)) / len(seg)
    plt.figure(figsize=(7.3, 2.7))
    plt.plot(freq / 1000, 20 * np.log10(np.maximum(amp, 1e-10)))
    plt.xlim(45, 55)
    plt.ylim(-100, 0)
    plt.axvline(50, ls=':', color='gray', label='Suppressed center')
    plt.xlabel('Equivalent IF frequency (kHz)')
    plt.ylabel('Amplitude (dBFS)')
    plt.legend()
    save('02_spectrum')

    # Forward and backward filtering squares the single-pass magnitude response.
    sos = signal.butter(6, [300, 3400], btype='bandpass', fs=FS, output='sos')
    f, h = signal.sosfreqz(sos, worN=40000, fs=FS)
    plt.figure(figsize=(7.3, 2.7))
    plt.plot(f, 20 * np.log10(np.maximum(abs(h) ** 2, 1e-09)))
    plt.xlim(0, 8000)
    plt.ylim(-100, 2)
    plt.axvspan(300, 3400, alpha=0.1, label='Voice passband')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Offline zero-phase gain (dB)')
    plt.legend()
    save('03_filter')

    # Phase response: exact coherent projection, numerical means
    phases = np.arange(0, 181, 15)
    meas = [np.dot(refa[mask], bp((a * np.exp(1j * p * pi / 180)).real)[mask]) / np.dot(refa[mask], refa[mask]) for p in phases]
    plt.figure(figsize=(7.3, 2.7))
    plt.plot(phases, np.cos(np.deg2rad(phases)), label='Theory cos(phi)')
    plt.scatter(phases, meas, s=19, label='Numerical')
    plt.xlabel('Phase error (degrees)')
    plt.ylabel('Signed amplitude ratio')
    plt.legend()
    save('04_phase')

    # SNR sweep with no CFO, fixed coherent reference; repeated trial points
    snr_rows = []
    curves = {}
    for db in [0, 5, 10, 15, 20, 25, 30]:
        vals = []
        for trial in range(3):
            y = channel(a, db)
            r, _, _ = recover(y, a, False)
            vals.append(snr(r, refa))
            curves[db] = r
        snr_rows.append([db, float(np.mean(vals)), float(np.std(vals))])
    plt.figure(figsize=(7.3, 2.8))
    arr = np.array(snr_rows)
    plt.errorbar(arr[:, 0], arr[:, 1], yerr=arr[:, 2], marker='o', label='Behavioral model')
    plt.plot(arr[:, 0], arr[:, 0], ls='--', label='Unity reference')
    plt.xlabel('Input in-band SNR (dB)')
    plt.ylabel('Recovered audio SNR (dB)')
    plt.legend()
    save('05_snr')
    plt.figure(figsize=(7.3, 3.2))
    ix = (t > 0.22) & (t < 0.233)
    plt.plot(t[ix] * 1000.0, refa[ix], label='Reference')
    plt.plot(t[ix] * 1000.0, curves[0][ix], alpha=0.65, label='0 dB input')
    plt.plot(t[ix] * 1000.0, curves[20][ix], alpha=0.8, label='20 dB input')
    plt.xlabel('Time (ms)')
    plt.ylabel('Normalized audio')
    plt.legend(ncol=3, fontsize=8)
    save('06_noise_audio')

    # Frequency-offset sweep
    freq_rows = []
    example = None
    for df in [-24500, -5000, -100, 0, 17, 100, 5000, 24500]:
        y = channel(a, 20, df, 0.7)
        un, _, _ = recover(y, a, False)
        rec, est, ph = recover(y, a, True)
        freq_rows.append([df, est, est - df, snr(un, refa), snr(rec, refa)])
        if df == 17:
            example = (un, rec)
    plt.figure(figsize=(7.3, 3.1))
    ix = (t > 0.18) & (t < 0.3)
    plt.plot(t[ix][::30] * 1000.0, refa[ix][::30], label='Reference', lw=1)
    plt.plot(t[ix][::30] * 1000.0, example[0][ix][::30], label='Uncorrected', alpha=0.65, lw=0.8)
    plt.plot(t[ix][::30] * 1000.0, example[1][ix][::30], label='Corrected', alpha=0.65, lw=0.8)
    plt.xlabel('Time (ms)')
    plt.ylabel('Normalized audio')
    plt.legend(ncol=3, fontsize=8)
    save('07_offset')

    # Link calculations; PTx is average at SMA. 8 dBi gain, 3 dB feed/filter loss each side.
    d = 1.1
    G = 8
    L = 3
    fade = 10
    nf = 3
    target = 15
    thermal = -174 + 10 * np.log10(B) + nf
    links = []
    for fmhz in [915, 2450]:
        tx = -19 if fmhz == 915 else -15
        fspl = 32.44 + 20 * np.log10(d) + 20 * np.log10(fmhz)
        rx = tx - L + G - fspl + G - L
        robust = rx - fade
        links.append([fmhz, fspl, rx, robust, thermal, robust - thermal, robust - thermal - target])

    # Concurrent reciprocal channels: operate both signal chains with common time base.

    # Local TX residual enters each receiver as conservative equivalent in-band noise.
    west_snr = links[1][5]
    east_snr = links[0][5]
    y_w = channel(b, west_snr, 2450, 0.62, inr=-10)
    y_e = channel(a, east_snr, -915, -0.41, inr=-10)
    r_w, estw, _ = recover(y_w, b)
    r_e, este, _ = recover(y_e, a)
    full = [['West receives East', west_snr, estw, snr(r_w, refb)], ['East receives West', east_snr, este, snr(r_e, refa)]]
    plt.figure(figsize=(7.3, 4.0))
    ix = (t > 0.24) & (t < 0.263)
    for i, (ref, out, name) in enumerate([(refb, r_w, 'West receives East (2.45 GHz)'), (refa, r_e, 'East receives West (915 MHz)')], 1):
        plt.subplot(2, 1, i)
        plt.plot(t[ix] * 1000.0, ref[ix], label='Remote reference')
        plt.plot(t[ix] * 1000.0, out[ix], alpha=0.75, label='Recovered')
        plt.ylabel('Amplitude')
        plt.title(name, fontsize=10)
        plt.legend(loc='upper right', fontsize=8)
    plt.xlabel('Time (ms)')
    save('08_full_duplex')

    # Equivalent residual leakage sweep at worst modeled receive SNR
    introws = []
    for inr in [-20, -10, 0, 10, 20]:
        y = channel(b, west_snr, 2450, 0.62, inr=inr)
        r, _, _ = recover(y, b)
        introws.append([inr, snr(r, refb)])
    plt.figure(figsize=(7.3, 2.7))
    ar = np.array(introws)
    plt.plot(ar[:, 0], ar[:, 1], marker='o', label='Model')
    plt.axhline(15, ls='--', label='Design target')
    plt.xlabel('Equivalent in-band interference / thermal noise (dB)')
    plt.ylabel('Recovered audio SNR (dB)')
    plt.legend()
    save('09_interference')

    # Distance sensitivity (same design assumptions), not actual survey
    plt.figure(figsize=(7.3, 2.7))
    dist = np.linspace(0.3, 2.5, 100)
    for fmhz in [915, 2450]:
        tx = -19 if fmhz == 915 else -15
        fspl = 32.44 + 20 * np.log10(dist) + 20 * np.log10(fmhz)
        s = tx - 2 * L + 2 * G - fspl - fade - thermal
        plt.plot(dist, s, label=f'{fmhz} MHz')
    plt.axhline(15, ls='--', color='gray', label='Target')
    plt.axvline(d, ls=':', color='gray')
    plt.xlabel('Distance (km)')
    plt.ylabel('Predicted in-band SNR (dB)')
    plt.legend()
    save('10_link')

    # Preserve the tables used by the report and the matching audio pairs.
    tables = [
        ("snr", snr_rows, ["input_snr_db", "mean_output_snr_db", "std_db"]),
        ("offset", freq_rows, ["offset_hz", "estimated_hz", "error_hz",
                               "uncorrected_snr_db", "corrected_snr_db"]),
        ("link", links, ["freq_mhz", "fspl_db", "rx_dbm", "rx_after_fade_dbm",
                         "noise_dbm", "snr_db", "margin_db"]),
        ("full_duplex", full, ["direction", "input_snr_db", "estimated_offset_hz", "output_snr_db"]),
        ("interference", introws, ["inr_db", "output_snr_db"]),
        ("phase", list(zip(phases, meas)), ["phase_deg", "measured_ratio"])
    ]
    for name, rows, header in tables:
        with (ROOT / (name + ".csv")).open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(header)
            writer.writerows(rows)
    for name, x in [("west_original", a), ("east_original", b),
                    ("west_recovered", r_w), ("east_recovered", r_e)]:
        audio = signal.resample_poly(x, 2, 125)
        write(ROOT / (name + ".wav"), FA, np.int16(np.clip(audio, -1, 1) * 32767))
    summary = {
        "papr_db": {"west": 10*np.log10(np.max(a*a)/np.mean(a*a)),
                    "east": 10*np.log10(np.max(b*b)/np.mean(b*b))},
        "links": links, "full": full, "offsets": freq_rows,
        "snr": snr_rows, "interference": introws
    }
    text = json.dumps(summary, indent=2)
    (ROOT / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
