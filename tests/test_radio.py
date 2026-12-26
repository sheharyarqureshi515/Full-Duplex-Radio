"""Fast checks for the radio model. Run with python -m unittest discover -s tests."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import radio_model as model
from link_checks import PENALTY_DB, TARGET_DB, link_snr
from ESE342_speech import link_budget


class RadioTests(unittest.TestCase):
    def setUp(self):
        self.original_rng = model.rng
        model.rng = np.random.default_rng(342)

    def tearDown(self):
        model.rng = self.original_rng

    def test_link_budgets_match_across_scripts(self):
        for freq, tx, expected in [(915, -19, 21.18), (2450, -15, 16.62)]:
            with self.subTest(mhz=freq):
                snr = link_snr(freq, tx, 3.0)
                self.assertAlmostEqual(snr, expected, places=2)
                self.assertAlmostEqual(snr, link_budget(freq, tx), places=6)

    def test_return_link_margin_crosses_threshold(self):
        nominal = link_snr(2450, -15, 3.0) - PENALTY_DB - TARGET_DB
        extra_loss = link_snr(2450, -15, 4.0) - PENALTY_DB - TARGET_DB
        self.assertAlmostEqual(nominal, 1.21, places=2)
        self.assertAlmostEqual(extra_loss, -0.79, places=2)
        self.assertAlmostEqual(nominal - extra_loss, 2.0)

    def test_carrier_recovery(self):
        # Independent noise draw. The full offset sweep uses a different RNG state.
        received = model.channel(model.a, 20, df=17, phase=0.7)
        raw, _, _ = model.recover(received, model.a, correct=False)
        corrected, estimate, _ = model.recover(received, model.a)
        self.assertAlmostEqual(estimate, 17, delta=0.05)
        uncorrected_snr = model.snr(raw, model.refa)
        corrected_snr = model.snr(corrected, model.refa)
        self.assertGreater(corrected_snr - uncorrected_snr, 20)
        self.assertGreater(corrected_snr, TARGET_DB)

    def test_both_directions_with_interference(self):
        for mhz, tx, df, phase, message, reference in [
            (915, -19, -915, -0.41, model.a, model.refa),
            (2450, -15, 2450, 0.62, model.b, model.refb),
        ]:
            with self.subTest(mhz=mhz):
                received = model.channel(message, link_snr(mhz, tx, 3), df, phase, inr=-10)
                audio, estimate, _ = model.recover(received, message)
                self.assertAlmostEqual(estimate, df, delta=0.05)
                self.assertGreater(model.snr(audio, reference), TARGET_DB)


if __name__ == "__main__":
    unittest.main()
