"""Supplementary simulations for ESE 342 Project 1.

Compare the channel filters in Section 5.3.5 and test the reference offsets
and 2.45 GHz feed losses in Section 5.3.8. All results are simulations.
"""
from pathlib import Path
import csv
import numpy as np
import radio_model as sim

OUTPUT = Path(__file__).resolve().parents[1] / "rerun" / "link_checks"
INR_DB = -10.0
TARGET_DB = 15.0
TRIALS = 3
PENALTY_DB = 10 * np.log10(1 + 10 ** (INR_DB / 10))
NOISE_DBM = -174 + 10 * np.log10(sim.B) + 3


def link_snr(mhz, tx_dbm, loss_db):
    """Signal power over in-band noise. loss_db applies at both ends."""
    free_space = 32.44 + 20 * np.log10(1.1) + 20 * np.log10(mhz)
    received = tx_dbm + 2 * (8 - loss_db) - free_space - 10
    return received - NOISE_DBM


def write_table(filename, headings, rows):
    with (OUTPUT / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headings)
        for row in rows:
            writer.writerow([round(float(x), 6) if isinstance(x, (float, np.floating))
                             else x for x in row])


def offset_table():
    # Positive ppm means the east reference is higher than the west reference.
    # Use opposite frequency-error signs on the two reciprocal paths.
    # Each trial holds the noise draws fixed across offset cases for that path.
    rows = []
    for mhz, tx, sign, message, reference, phase in [
        (915, -19, -1, sim.a, sim.refa, -0.41),
        (2450, -15, 1, sim.b, sim.refb, 0.62),
    ]:
        snr_in = link_snr(mhz, tx, 3.0)
        for ppm in [-50, -12, -10, -5, -1, 0, 1, 5, 10, 12, 50]:
            df = sign * mhz * ppm
            scores = []
            errors = []
            for trial in range(TRIALS):
                sim.rng = np.random.default_rng([342, mhz, trial])
                raw = sim.channel(message, snr_in, df, phase, inr=INR_DB)
                audio, estimate, _ = sim.recover(raw, message)
                scores.append(sim.snr(audio, reference))
                errors.append(abs(estimate - df))
            rows.append([mhz, ppm, df, int(abs(df) <= 25000), snr_in,
                         snr_in - PENALTY_DB, np.mean(scores), min(scores),
                         max(scores), max(errors), sum(x >= TARGET_DB for x in scores)])
    write_table("reference_error.csv",
                ["rf_mhz", "east_minus_west_ppm", "applied_offset_hz",
                 "within_nominal_search", "input_snr_db", "input_sinr_db",
                 "mean_audio_snr_db", "min_audio_snr_db", "max_audio_snr_db",
                 "max_absolute_error_hz", "audio_trials_at_least_15_db_of_3"], rows)


def channel_filter_test():
    """Measure the signed difference SNR(-24.5 kHz) minus SNR(+24.5 kHz).

    Use Section 5.3.5's synthetic signal, 20 dB input SNR and 0.7 rad phase.
    Each seed generates one independent trial. Resetting the generator makes
    both offsets and both cutoffs use the same input noise in that trial.
    """
    saved_rng = sim.rng
    rows = []
    try:
        for cutoff in (100000, 150000):
            values = []
            for seed in range(342, 342 + TRIALS):
                scores = []
                for offset in (-24500, 24500):
                    sim.rng = np.random.default_rng(seed)
                    received = sim.channel(sim.a, 20.0, offset, 0.7,
                                           channel_cutoff_hz=cutoff)
                    audio, _, _ = sim.recover(received, sim.a)
                    scores.append(sim.snr(audio, sim.refa))
                delta = scores[0] - scores[1]
                values.append([scores[0], scores[1], delta])
                rows.append([cutoff, seed, *values[-1]])
            averages = np.mean(values, axis=0)
            rows.append([cutoff, "mean", *averages])
            print(f"{cutoff / 1000:.0f} kHz filter, mean signed SNR gap "
                  f"{averages[-1]:.3f} dB")
    finally:
        sim.rng = saved_rng
    write_table("channel_filter.csv",
                ["channel_cutoff_hz", "seed", "audio_snr_minus_24500_hz_db",
                 "audio_snr_plus_24500_hz_db", "signed_gap_db"], rows)


def loss_table():
    # Each 2.45 GHz leg contains one ZFBP-2400-S+, one 141-12SM+ and one 141-12SMNM+.
    # Single-end losses use the filter's passband and the two cables' 2-6 GHz specifications.
    # Model the 8 dBi gain at the L-com HG2409P-NF connector. Check that reference
    # plane before adding any separate loss for the fixed antenna lead.
    # The sums omit mismatch, extra adapters and other installation losses.
    rows = []
    for name, loss in [
        ("typical_component_sum", 2.20 + 0.27 + 0.36),
        ("report_assumption", 3.0),
        ("additional_half_db_per_end", 3.5),
        ("additional_one_db_per_end", 4.0),
        ("maximum_component_sum", 3.50 + 0.54 + 0.68),
    ]:
        snr_in = link_snr(2450, -15, loss)
        sinr_in = snr_in - PENALTY_DB
        rows.append([name, loss, 2 * loss, snr_in, snr_in - TARGET_DB,
                     sinr_in, sinr_in - TARGET_DB])
    write_table("feed_loss.csv",
                ["case", "loss_per_end_db", "combined_loss_db", "input_snr_db",
                 "snr_margin_db", "input_sinr_db", "sinr_margin_db"], rows)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    channel_filter_test()
    loss_table()
    offset_table()
    print("Wrote channel_filter.csv, feed_loss.csv and reference_error.csv under rerun/link_checks.")
