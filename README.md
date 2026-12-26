# Full-Duplex Radio Design and Simulation

Can two people 1.1 km apart on Stony Brook University's campus talk and listen at the same time? I designed a two-station radio and wrote a Python simulation to test how well it could recover speech when the receivers were slightly out of tune.

**Both simulated paths exceeded the 15 dB audio target.** A separate check showed that the 2.45 GHz receiver had only 1.21 dB of input margin after accounting for interference.

[Five-page project overview](docs/Full-Duplex-Radio.pdf) · [Python source](code/) · [Simulation results](results/) · [Bill of materials](docs/BOM.csv)

## What happens when the receiver is out of tune?

With a 17 Hz frequency offset and a 0.7 radian phase error, the recovered waveform faded and flipped polarity. In this synthetic test, correcting frequency and phase raised the audio signal-to-noise ratio (SNR) from **−1.64 to 23.61 dB** at 20 dB input SNR.

![The orange waveform fades and reverses before correction. The recovered green waveform follows the gray reference after correction.](docs/carrier-recovery.png)

The receiver squares the complex signal and uses a fast Fourier transform (FFT) to locate the peak at twice the frequency error. It corrects frequency and phase, then uses a known 120 ms tone to determine the correct polarity. The [offset sweep](results/synthetic/offset.csv) covers eight cases from −24.5 to +24.5 kHz.

## How the link works

1. **Separate the two directions.** West Campus sends at 915 MHz and East Campus sends at 2.45 GHz in the proposed design. Each station can listen on the other band while transmitting.
2. **Prepare the speech.** The transmitter keeps the 300 to 3,400 Hz voice band and applies double-sideband suppressed-carrier (DSB-SC) modulation at a 50 kHz intermediate frequency. This moves the speech away from the receiver's DC offset.
3. **Model the channel.** Each radio frequency sets the path loss in the link budget. The simulation processes complex samples at 1 MS/s and adds noise, residual interference, tuning errors, DC offset and 12-bit quantization.
4. **Recover and score the audio.** The receiver corrects the carrier and filters the audio. The scoring code compares the output against the original signal passed through the same voice filter.

## Results

| Direction | RF center | Receiver input SNR | Synthetic audio SNR | Recorded speech SNR |
| --- | ---: | ---: | ---: | ---: |
| West to East | 915 MHz | 21.18 dB | 24.14 dB | **24.08 dB** |
| East to West | 2.45 GHz | 16.62 dB | 19.97 dB | **19.49 dB** |

The [synthetic test](results/synthetic/full_duplex.csv) uses two generated signals. The [speech test](results/speech/speech_results.csv) used two separate four-second recordings. The original recordings are private. Repeating the experiment with different speech will give different scores.

**Why the return path matters.** At 2.45 GHz, the receiver input signal-to-interference-plus-noise ratio (SINR) was 16.21 dB. Increasing cable and filter loss from 3 to 4 dB at **each** end dropped it to 14.21 dB, below the 15 dB input target. This is a separate calculation from the recovered audio SNR. See the [loss calculations](results/link_checks/feed_loss.csv) and [interference sweep](results/synthetic/figures/09_interference.png).

## Run the simulation

Use Python 3.12 with the pinned dependencies. Run these commands from the directory containing `README.md`. The synthetic demo needs no microphone or radio hardware.

**Windows PowerShell**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe code\simulate.py
.\.venv\Scripts\python.exe code\link_checks.py
~~~

**macOS or Linux**

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python code/simulate.py
.venv/bin/python code/link_checks.py
~~~

The four automated tests check the link budgets, loss margin, carrier recovery and both directions under interference. The scripts write new results to `rerun/` and leave the reference results intact. Open `rerun/synthetic/figures/08_full_duplex.png` to compare the waveforms, or [view the saved plot](results/synthetic/figures/08_full_duplex.png).

### Try the audio comparison

After running `simulate.py`, test the listening page with the generated audio. In the same terminal, run the command for your system.

~~~powershell
.\.venv\Scripts\python.exe code\ESE342_speech.py --files rerun\synthetic\west_original.wav rerun\synthetic\east_original.wav --no-open
~~~

~~~sh
.venv/bin/python code/ESE342_speech.py --files rerun/synthetic/west_original.wav rerun/synthetic/east_original.wav --no-open
~~~

Open `listen.html` in the newest folder under `rerun/speech/`. This exercises the speech pipeline with synthetic inputs. For a voice trial, use two PCM WAV files of 0.3 to 6 seconds each, West first and East second. The script saves local copies of the input clips. Keep recordings in `local-audio/` and generated files in `rerun/`. Both directories are ignored by Git.

To record directly from a microphone, install `requirements-mic.txt` with the same virtual environment and run [ESE342_speech.py](code/ESE342_speech.py) without arguments.

## Hardware and limitations

The design pairs a Raspberry Pi 4 with an ADALM-PLUTO radio using the AD9363 transceiver at each station. The [two-station estimate](docs/BOM.csv) was **$2,295.45** including a 15% contingency in December 2026. It excludes mounting, enclosures, weatherproofing, shipping, taxes, labor and test equipment.

This is an offline simulation. The model assumes 8 dBi antennas, 10 dB of excess path loss and residual interference 10 dB below thermal noise. It evaluates the two directions on a shared time axis. Hardware tests would need to establish actual antenna isolation, feed losses, transmitter clipping, latency and coverage on campus.

## Project background

**Sheharyar Qureshi** · Team lead, ESE 342 Communication Systems, Stony Brook University, Fall 2026

I designed the radio architecture, selected components, wrote the Python model and evaluated the results for a three-person course project. This portfolio version includes the four original Python modules, selected results and additional automated tests.
