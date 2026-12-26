"""Shared 0.65 s DSB-SC signal model for simulate.py and link_checks.py.

Frequencies use hertz. Time uses seconds. The West and East messages are
a and b respectively. White noise and residual interference are independent.
"""
import numpy as np
from scipy import signal

FS = 1000000
FA = 16000
IF = 50000
B = 6800
DUR = 0.65
TRAIN = 0.12
N = int(FS * DUR)
t = np.arange(N) / FS
ta = np.arange(int(FA * DUR)) / FA
mask = (t > 0.16) & (t < 0.61)
rng = np.random.default_rng(342)
pi = np.pi

def bp(x, lo=300, hi=3400, fs=FS):
    return signal.sosfiltfilt(signal.butter(6, [lo, hi], btype='bandpass', fs=fs, output='sos'), x)

def lp(x, hi, fs=FS):
    return signal.sosfiltfilt(signal.butter(6, hi, fs=fs, output='sos'), x)

def msg(f0, shift):
    """Harmonic test signal with a 120 ms, 1 kHz preamble."""
    u = ta - TRAIN
    env = (0.6 + 0.25 * np.sin(2 * pi * 4.2 * u + shift)) * (0.6 + 0.3 * np.sin(2 * pi * 2.1 * u) ** 2)
    s = env * sum((np.cos(2 * pi * f0 * k * u + shift * k) / k ** 0.7 for k in range(2, 15) if 350 < f0 * k < 3200))
    s = bp(s, fs=FA)
    s = np.tanh(s / (1.1 * np.std(s)))
    s = bp(s, fs=FA)
    s = 0.14 * s / np.sqrt(np.mean(s[ta > TRAIN] ** 2))
    s[ta < TRAIN] = 0.14 * np.sqrt(2) * np.cos(2 * pi * 1000 * ta[ta < TRAIN])
    return signal.resample_poly(s, 125, 2)[:N]
a = msg(155, 0.1)
b = msg(210, 0.8)

def power(x):
    return np.mean(np.abs(x[mask]) ** 2)

def snr(y, x):
    return 10 * np.log10(power(x) / max(power(y - x), 1e-30))

def quant(x):
    return (np.clip(np.round(x.real * 2047), -2048, 2047) + 1j * np.clip(np.round(x.imag * 2047), -2048, 2047)) / 2047

def channel(m, db, df=0, phase=0, inr=None, nonideal=True, *, channel_cutoff_hz=100000):
    """Complex low IF. db is the 6.8 kHz input SNR, df the carrier error.
    inr (dB) controls the added noise relative to the thermal component.
    channel_cutoff_hz sets the first low-pass filter before IF removal.
    The baseband filter in recover() stays at 35 kHz for every run.
    """
    x = m * np.exp(2j * pi * (IF + df) * t + 1j * phase)
    nv = power(m) * FS / B / 10 ** (db / 10)
    w = np.sqrt(nv / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    y = x + w
    if inr is not None:
        v = np.sqrt(nv * 10 ** (inr / 10) / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
        y += v
    if nonideal:
        # Fixed DC offset at the receiver, 50 dB below the desired signal.
        y += np.sqrt(power(m) * 1e-05)
    y = lp(y, channel_cutoff_hz)
    if nonideal:
        scale = 0.75 / max(np.max(np.abs(y.real)), np.max(np.abs(y.imag)), 1e-12)
        y = quant(y * scale) / scale
    return y

def recover(y, m, correct=True):
    """Use the squared waveform for frequency and phase acquisition.
    Only the known tone in m is used to resolve the 180-degree ambiguity.
    """
    z = lp(y * np.exp(-2j * pi * IF * t), 35000)
    if correct:
        q = z * z
        nfft = 2 ** int(np.ceil(np.log2(2 * N)))
        sp = np.abs(np.fft.fft(q * np.hanning(N), nfft))
        ff = np.fft.fftfreq(nfft, 1 / FS)
        # Squaring doubles the offset. The search covers about +/-25 kHz before squaring.
        allowed = np.where(np.abs(ff) <= 50000)[0]
        k = allowed[np.argmax(sp[allowed])]
        l = np.log(np.maximum(sp[[(k - 1) % nfft, k, (k + 1) % nfft]], 1e-30))
        frac = 0.5 * (l[0] - l[2]) / (l[0] - 2 * l[1] + l[2] + 1e-30)
        df = (ff[k] + frac * FS / nfft) / 2
        z = z * np.exp(-2j * pi * df * t)
        ph = np.angle(np.mean(z * z)) / 2
        z = z * np.exp(-1j * ph)
        tr = (t > 0.02) & (t < 0.1)
        z *= 1 if np.dot(z.real[tr], m[tr]) >= 0 else -1
    else:
        df = 0
        ph = 0
    return (bp(z.real), df, ph)
refa = bp(a)
refb = bp(b)
