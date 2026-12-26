"""ESE 342 Project 1 | Optional recorded-speech demonstration.

Python 3 with numpy and scipy. Live recording also needs sounddevice.
Run in a terminal. Examples after installing the dependencies

    python code/ESE342_speech.py
    python code/ESE342_speech.py --files west.wav east.wav
    python code/ESE342_speech.py --devices
    python code/ESE342_speech.py --device 1 --seconds 5

Each invocation makes a fresh local folder under rerun/speech. No network
or radio hardware is used. The original simulate.py and its results stay intact.
The default records two separate takes, one per direction, after you press Enter.
Use --files with two mono or stereo PCM WAVs, 0.3 to 6 seconds each, to skip
the microphone entirely. The two saved input files can be used for a repeat run.
"""
from pathlib import Path
import argparse
import csv
from datetime import datetime
import math
import os
import sys
import time

import numpy as np
from scipy import signal
from scipy.io import wavfile

AUDIO = 16_000
FS = 1_000_000
IF_HZ = 50_000
BANDWIDTH = 6_800
TRAIN = 1_920                    # 120 ms at 16 kHz
GUARD = 320                      # 20 ms for filter settling at either edge
FIRST = TRAIN + GUARD
INR_DB = -10.0
SEED = 342
LIMIT = 6.0
# Source, destination, RF MHz, average TX dBm, offset Hz, phase radians
LINKS = (("west", "east", 915, -19, -915, -0.41),
         ("east", "west", 2450, -15, 2450, 0.62))


def rms(x):
    return float(np.sqrt(np.mean(np.abs(x)**2)))


def peak(x):
    return float(np.max(np.abs(x)))


def pcm(x):
    return np.clip(np.rint(x * 32768), -32768, 32767).astype(np.int16)


def bandpass(x, rate):
    sos = signal.butter(6, (300, 3400), btype="bandpass", fs=rate, output="sos")
    return signal.sosfiltfilt(sos, x)


def lowpass(x, cutoff):
    sos = signal.butter(6, cutoff, fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x)


def prepare(rate, x):
    """Return the saved mono input and a level-controlled voice-band copy."""
    if not 8000 <= rate <= 192000 or x.ndim not in (1, 2):
        raise ValueError("Use an 8 to 192 kHz mono or stereo recording.")
    if not 0.30 <= len(x) / rate <= LIMIT:
        raise ValueError("Each clip must be 0.3 to 6 seconds. Trim longer clips first.")
    if x.dtype.kind == "u":
        x = (x.astype(float) - 128) / 128
    elif x.dtype.kind == "i":
        # SciPy left-justifies 24-bit PCM in a 32-bit integer.
        x = x.astype(float) / (2 ** (8 * x.dtype.itemsize - 1))
    else:
        x = x.astype(float)
    if x.ndim == 2:
        if x.shape[1] not in (1, 2):
            raise ValueError("Use a mono or stereo WAV file.")
        x = x.mean(axis=1)
    if not np.isfinite(x).all():
        raise ValueError("The input contains nonfinite audio samples.")
    if np.mean(np.abs(x) >= 0.999) > 0.001:
        print("  Warning: possible clipping. A quieter take may sound better.")
    original = pcm(x)
    g = math.gcd(rate, AUDIO)
    samples = signal.resample_poly(original.astype(float) / 32768, AUDIO // g, rate // g)
    speech = bandpass(samples, AUDIO)
    level = rms(speech)
    if level < 0.0001 or peak(speech) < 0.001:
        raise ValueError("Almost silent. Check the microphone and speak closer to it.")
    return rate, original, speech * (0.14 / level)


def get_mic_module():
    try:
        import sounddevice as sd
    except (ImportError, OSError) as e:
        raise ValueError('Install microphone support with "' + sys.executable +
                         '" -m pip install sounddevice or use --files west.wav east.wav.') from e
    return sd


def record_pair(args):
    sd = get_mic_module()
    takes = []
    try:
        info = sd.query_devices(args.device, "input")
        rate = round(info["default_samplerate"])
        nch = 1
        try:
            sd.check_input_settings(device=args.device, samplerate=rate,
                                    channels=1, dtype="float32")
        except sd.PortAudioError:
            nch = 2
            sd.check_input_settings(device=args.device, samplerate=rate,
                                    channels=2, dtype="float32")
        print(f"Input device: {info['name']} at {rate} Hz.")
        print("Only the two timed takes are recorded. You may speak both parts.")
        for who, example in [("WEST", "The blue train leaves at four fifteen."),
                             ("EAST", "Meet me at gate number seven.")]:
            while True:
                print(f'\n{who} | {args.seconds:g} seconds. Example: "{example}"')
                input("Press Enter when ready. Wait for SPEAK NOW. ")
                for count in (3, 2, 1):
                    print(count, end="  ", flush=True)
                    time.sleep(0.65)
                take = sd.rec(round(args.seconds * rate), samplerate=rate, channels=nch,
                              dtype="float32", device=args.device)
                print("SPEAK NOW", flush=True)
                status = sd.wait()
                print("Recording stopped.")
                if status and status.input_overflow:
                    print("Some audio samples were lost. Please repeat this take.")
                    continue
                try:
                    result = prepare(rate, take)
                except ValueError as exc:
                    print("  " + str(exc))
                    if input("Press Enter to retry or Q to stop. ").strip().lower() == "q":
                        raise KeyboardInterrupt
                    continue
                if input("Enter to keep this take, or R then Enter to redo it. ").lower().strip() != "r":
                    takes.append(result)
                    break
    except (sd.PortAudioError, OSError, IndexError) as err:
        raise ValueError(f"Microphone unavailable. {err}\nCheck the default input and microphone "
                         "permissions, use --devices then --device NUMBER, or use --files.") from err
    finally:
        sd.stop()
    return takes


def link_budget(mhz, tx):
    """Original 1.1 km link model with 8 dBi per antenna, 3 dB loss per end."""
    path_loss = 32.44 + 20 * math.log10(1.1) + 20 * math.log10(mhz)
    received_dbm = tx + 2 * (8 - 3) - path_loss - 10
    noise_dbm = -174 + 10 * math.log10(BANDWIDTH) + 3
    return received_dbm - noise_dbm


def transmit(speech, longest):
    """One known prefix per sentence. Zero-pad to a shared two-way time axis."""
    samples = np.zeros(FIRST + longest + GUARD)
    samples[:TRAIN] = 0.14 * np.sqrt(2) * np.cos(2*np.pi*1000*np.arange(TRAIN)/AUDIO)
    samples[FIRST:FIRST + len(speech)] = speech
    return signal.resample_poly(samples, 125, 2)


def channel(m, t, mhz, snr_db, offset_hz, phase, n_audio):
    """Real message on a complex low IF. Same impairments as simulate.py."""
    rng = np.random.default_rng([SEED, mhz])
    # The noise level uses the recorded interval, including natural pauses.
    first = FIRST * FS // AUDIO
    end = ((FIRST + n_audio) * FS + AUDIO - 1) // AUDIO
    power = np.mean(m[first:end] ** 2)
    variance = power * FS / BANDWIDTH / 10 ** (snr_db / 10)
    y = np.exp(1j * (2*np.pi*(IF_HZ + offset_hz)*t + phase))
    y *= m
    # Separate complex Gaussian draws for thermal and residual in-band TX noise.
    for factor in (1.0, 10 ** (INR_DB / 10)):
        sigma = math.sqrt(variance * factor / 2)
        y.real += sigma * rng.standard_normal(len(t))
        y.imag += sigma * rng.standard_normal(len(t))
    y += np.sqrt(power * 1e-5)  # illustrative fixed receiver DC offset
    y = lowpass(y, 100_000)
    scale = 0.75 / max(peak(y.real), peak(y.imag), 1e-12)
    for component in (y.real, y.imag):
        component[:] = np.clip(np.rint(component * scale * 2047), -2048, 2047) / (2047 * scale)
    return y


def estimate_offset(z):
    """Peak of the squared signal at twice the frequency error, as in simulate.py."""
    n = len(z)
    nfft = 1 << (2*n - 1).bit_length()
    q = np.square(z)
    q *= np.hanning(n)
    spectrum = np.abs(np.fft.fft(q, nfft))
    # Search signed bins between -50 and +50 kHz without a full frequency array.
    limit = 50_000 * nfft // FS
    pos = int(np.argmax(spectrum[:limit + 1]))
    neg = int(np.argmax(spectrum[-limit:])) - limit
    k = pos if spectrum[pos] >= spectrum[neg] else neg
    left, mid, right = np.log(np.maximum(spectrum[[k-1, k, k+1]], 1e-30))
    frac = 0.5 * (left - right) / (left - 2*mid + right + 1e-30)
    return (k + frac) * FS / (2*nfft)


def recover(y, t):
    """The receiver has the known training tone, never the original speech."""
    y *= np.exp(-2j*np.pi*IF_HZ*t)
    z = lowpass(y, 35_000)
    estimate = estimate_offset(z)
    z *= np.exp(-2j*np.pi*estimate*t)
    phase = np.angle(np.mean(z*z)) / 2
    z *= np.exp(-1j*phase)
    training = slice(int(0.02*FS) + 1, int(0.10*FS))
    known = np.cos(2*np.pi*1000*t[training])
    if np.dot(z.real[training], known) < 0:
        z *= -1
    return bandpass(z.real, FS), estimate


def simulate_one(folder, speech, length, link):
    source, destination, mhz, tx, df, phase = link
    snr_in = link_budget(mhz, tx)
    print(f"Simulating {source} -> {destination} at {mhz} MHz ...", flush=True)
    m = transmit(speech, length)
    t = np.arange(len(m), dtype=float) / FS
    keep = slice(FIRST, FIRST + len(speech))
    # Use a clean copy passed through the same receive filter for comparison.
    clean = signal.resample_poly(bandpass(m, FS), 2, 125)[keep].copy()
    y = channel(m, t, mhz, snr_in, df, phase, len(speech))
    del m
    recovered, estimate = recover(y, t)
    del y, t
    heard = signal.resample_poly(recovered, 2, 125)[keep].copy()
    # One shared listening gain preserves relative level and prevents WAV clipping.
    gain = 0.90 / max(peak(clean), peak(heard), 1e-12)
    reference = pcm(clean * gain)
    output = pcm(heard * gain)
    wavfile.write(folder / f"{source}_reference.wav", AUDIO, reference)
    wavfile.write(folder / f"{destination}_recovered.wav", AUDIO, output)
    # Score the actual saved PCM samples, with no timing or gain fit.
    ref = reference.astype(float)
    error = output.astype(float) - ref
    snr_out = 20 * math.log10(rms(ref) / max(rms(error), 1e-30))
    print(f"  Recovered at {destination}: {snr_out:.2f} dB audio SNR")
    return dict(source=source, receiver=destination, rf_mhz=mhz,
                seconds=round(len(speech)/AUDIO, 6), input_snr_db=round(snr_in, 6),
                offset_hz=df, estimate_hz=round(estimate, 6), audio_snr_db=round(snr_out, 6),
                inr_db=INR_DB, seed=SEED, frame_samples_16k=FIRST + length + GUARD)


def save_graph(folder, rows):
    """Plot the same audio samples that are used for the score."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.4), layout="constrained")
    for ax, row in zip(axes, rows):
        src, dst = row["source"], row["receiver"]
        _, x = wavfile.read(folder / f"{src}_reference.wav")
        _, y = wavfile.read(folder / f"{dst}_recovered.wav")
        t = np.arange(len(x)) / AUDIO
        ax.plot(t, y.astype(float)/32768, color="#cb512c", lw=0.65, label="Recovered")
        ax.plot(t, x.astype(float)/32768, color="#146698", lw=0.5, alpha=0.85, label="Reference")
        ax.set_title(f"{src.title()} to {dst.title()}  |  {row['rf_mhz']} MHz", loc="left", size=11)
        ax.set_title(f"Audio SNR  {row['audio_snr_db']:.2f} dB", loc="right", size=11)
        ax.set(xlabel="Time (s)", ylabel="Amplitude (full scale)", xlim=(0, len(x)/AUDIO),
               ylim=(-1.03, 1.03))
        ax.grid(alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", ncols=2, fontsize=8)
    fig.savefig(folder / "speech_comparison.png", dpi=170)
    plt.close(fig)


def make_page(folder, rows, mic):
    def player(filename, name):
        return (f'<div><b>{name}</b><audio controls preload="metadata" aria-label="{name}" '
                f'src="{filename}.wav"></audio><a href="{filename}.wav">{filename}.wav</a></div>')

    links = []
    for r in rows:
        src, dst = r["source"], r["receiver"]
        links.append(f"""
        <section><div class="heading"><h2>{src.title()} → {dst.title()} · {r['rf_mhz']} MHz</h2>
        <strong>Recovered audio SNR &nbsp;{r['audio_snr_db']:.2f} dB</strong></div>
        <div class="pair">{player(dst+'_recovered', '1. Recovered at '+dst.title())}
        {player(src+'_reference', '2. Clean reference from '+src.title())}</div>
        <p class="small">{r['seconds']:g} s &nbsp;·&nbsp; Input SNR {r['input_snr_db']:.2f} dB
        &nbsp;·&nbsp; Applied offset {r['offset_hz']:+d} Hz &nbsp;·&nbsp; Estimate {r['estimate_hz']:+.3f} Hz</p>
        <details><summary>Source before filtering</summary>{player(src+'_input',src.title()+' input')}</details>
        </section>""")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>ESE 342 | Speech comparison</title>
    <style>
    *{box-sizing:border-box}body{margin:0;color:#182f43;background:#f2f5f7;font:16px/1.5 system-ui,sans-serif}
    main{background:white;width:min(980px,100%);margin:18px auto;padding:28px clamp(14px,4vw,42px);border-top:5px solid #95213b}
    h1,h2,p{margin:0 0 10px}h1{font-size:clamp(25px,4vw,34px);letter-spacing:-.035em}
    h2{font-size:20px;margin:0}section{border-top:1px solid #d4dfe7;margin-top:18px;padding-top:18px}
    .heading{display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:7px;margin-bottom:15px}
    .pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:16px}
    audio{display:block;width:100%;height:42px;margin:6px 0}a,summary{color:#145f87}summary{cursor:pointer}
    .small,details,.pair a{font-size:14px}details div,.small{margin-top:10px}.small{color:#465d6a}
    strong{font-variant-numeric:tabular-nums;color:#04645e}.label{font-size:13px;letter-spacing:.07em;font-weight:700;color:#95213b}
    img{display:block;width:100%;margin:13px 0}details div{max-width:460px}
    @media print{main{margin:0}audio,details,.pair{display:none}section{break-inside:avoid}}
    </style><main><div class="label">ESE 342 &nbsp; / &nbsp; PROJECT 1 &nbsp; / &nbsp; OFFLINE SIMULATION</div>
    <h1>Speech over the two-way radio</h1>
    <p>Play the recovered clip first. Ask someone who has not seen the sentence to write it down.
    Play the clean reference and compare the words, especially numbers.</p>
    """
    source = "Two separate microphone takes" if mic else "Two supplied WAV files"
    page += "".join(links) + f"""
    <section><h2>Compare the waveforms</h2>
    <a href="speech_comparison.png"><img src="speech_comparison.png"
      alt="Overlaid clean and recovered speech in each direction"></a>
    <p><a href="speech_results.csv">Numerical results (CSV)</a> ·
       <a href="speech_comparison.png">Full-size plot</a></p></section>
    <section><h2>What the test measures</h2>
    <p>{source} provided the inputs. Each direction uses the original 1.1 km link budget, a 50 kHz
    intermediate frequency, 1 million complex samples per second, 12-bit quantization and
    residual interference 10 dB below thermal noise. Both paths use a common modeled time axis.
    The program processes them in sequence to reduce memory use.</p>
    <p>A known 120 ms tone resolves the sign of the recovered signal. The audio players and SNR
    comparisons omit this tone, the guard intervals and any end padding. Natural pauses remain.
    The clean reference goes through the same 300–3400 Hz receive filter as the recovered audio.
    The pair shares one listening gain. Audio SNR is 10 log₁₀ of the reference energy divided by
    the energy of the difference between the two saved 16 kHz PCM signals.</p>
    <p>The input recording may already contain room noise. This score measures the error the
    simulated radio adds. Check the words separately to assess intelligibility.
    No over-the-air measurements were made.</p>
    <p class="small">Each noise generator uses seed inputs 342 and the RF frequency in MHz.
    Keep both input WAVs and this program to reproduce the run. Keep personal recordings private
    unless the speakers agree to share them.</p></section></main></html>"""
    path = folder / "listen.html"
    path.write_text(page, encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description="Two-way speech test for the ESE 342 DSB-SC simulation.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--files", nargs=2, metavar=("WEST.wav", "EAST.wav"), type=Path,
                      help="Use two PCM WAVs instead of recording. Each can be 0.3 to 6 seconds.")
    mode.add_argument("--devices", action="store_true", help="List input devices and exit.")
    parser.add_argument("--device", type=int, help="Input number from --devices.")
    parser.add_argument("--seconds", type=float, default=4.0, help="Seconds per microphone take (1 to 6).")
    parser.add_argument("--no-open", action="store_true", help="Skip opening the local listening page.")
    args = parser.parse_args()
    if args.devices:
        sd = get_mic_module()
        for i, device in enumerate(sd.query_devices()):
            if device["max_input_channels"]:
                print(f"{i}  {device['name']}  ({sd.query_hostapis(device['hostapi'])['name']})")
        return
    print("ESE 342 | Recorded speech through an offline DSB-SC radio model")
    if args.files:
        takes = []
        for f in args.files:
            if f.suffix.lower() != ".wav":
                raise ValueError("Use PCM WAV files. Renaming an MP3 or M4A file will not convert it.")
            takes.append(prepare(*wavfile.read(f)))
    else:
        if not 1 <= args.seconds <= LIMIT:
            parser.error("--seconds must be between 1 and 6.")
        takes = record_pair(args)
    folder = Path(__file__).resolve().parents[1] / "rerun" / "speech" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(f"\nLocal results folder: {folder}")
    for link, (rate, original, _) in zip(LINKS, takes):
        wavfile.write(folder / (link[0] + "_input.wav"), rate, original)
    length = max(len(take[2]) for take in takes)
    rows = [simulate_one(folder, take[2], length, link) for link, take in zip(LINKS, takes)]
    with (folder / "speech_results.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_graph(folder, rows)
    page = make_page(folder, rows, not args.files)
    print(f"\nFinished. Open {page}")
    if os.name == "nt" and not args.no_open:
        try:
            os.startfile(str(page))
        except OSError:
            print("Open listen.html directly from the results folder.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nRecording or processing stopped.")
    except MemoryError:
        sys.exit("Memory is low. Close other apps and try --seconds 2.")
    except (ValueError, OSError, RuntimeError) as problem:
        sys.exit(f"\n{problem}")
