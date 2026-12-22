"""The Rust lap loop (sim_core/) must play every race exactly as the numpy one does."""

import pathlib
import sys
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'ai_engineer'))
import fitted_models as fm
import race_sim as sim
from test_race_sim import SILVERSTONE, field

ONE_STOP = sim.Candidate('One-stop (M-H)', 1, ['MEDIUM', 'HARD'], [25])
TWO_STOP = sim.Candidate('Two-stop (M-S-H)', 2, ['MEDIUM', 'SOFT', 'HARD'], [18, 35])
NO_STOP = sim.stay_out('MEDIUM')


@unittest.skipIf(sim.f1_sim_core is None, 'Rust core not installed (pip install ./sim_core)')
class ParityTests(unittest.TestCase):
    def check(self, state, profile=None, runs=150, **kwargs):
        s = sim.RaceSimulator(state, runs=runs, seed=7, profile=profile, **kwargs)
        for plan in (ONE_STOP, TWO_STOP, NO_STOP):
            rust, rust_comp = s._simulate(plan), s.last_compounds
            with mock.patch.object(sim, 'f1_sim_core', None):
                reference, ref_comp = s._simulate(plan), s.last_compounds
            np.testing.assert_allclose(rust, reference, rtol=0, atol=1e-6, err_msg=plan.label)
            np.testing.assert_array_equal(rust_comp, ref_comp, err_msg=plan.label)
        return s

    def test_dry_race(self):
        self.check(sim.RaceState(SILVERSTONE, 52, 11, field(20, player=8)), {'sc_probability': 0.0})

    def test_safety_car_and_vsc(self):
        profile = {'sc_probability': 0.9, 'vsc_probability': 0.9}
        for live in (0, 1, 2):
            with self.subTest(live=live):
                state = sim.RaceState(SILVERSTONE, 52, 11, field(20, player=8), safety_car=live)
                s = self.check(state, profile)
                self.assertTrue((s.status == 1).any() and (s.status == 2).any())

    def test_wet_and_drying_track(self):
        for compound in ('MEDIUM', 'INTERMEDIATE', 'WET'):
            for wetness in (0.1, 0.5, 0.9):
                with self.subTest(compound=compound, wetness=wetness):
                    state = sim.RaceState(
                        SILVERSTONE,
                        52,
                        11,
                        field(20, player=8, compound=compound),
                        wetness=wetness,
                        weather=1,
                    )
                    self.check(state)

    def test_new_shower(self):
        state = sim.RaceState(SILVERSTONE, 52, 11, field(20, player=8))
        s = self.check(state, {'rain_probability': 1.0})
        self.assertTrue(s.player_reacts.any())

    def test_player_calibration(self):
        state = sim.RaceState(SILVERSTONE, 52, 11, field(20, player=8))
        deg = fm.Range(0.02, 0.09, 0.2)
        self.check(state, player_deg=deg, player_deg_scale=1.7, player_life_scale=0.6)

    def test_tied_cars_and_hard_overtaking(self):
        cars = field(20, player=8, gap_step=0.0)
        self.check(sim.RaceState(SILVERSTONE, 52, 11, cars), {'overtaking': 5})

    def test_easy_overtaking_in_a_tight_field(self):
        cars = field(20, player=8, gap_step=0.4, pace_step=-0.1)  # the quick cars start at the back
        self.check(sim.RaceState(SILVERSTONE, 52, 11, cars), {'overtaking': 1})

    def test_one_car_and_last_lap(self):
        self.check(sim.RaceState(SILVERSTONE, 52, 11, field(1, player=0)))
        self.check(sim.RaceState(SILVERSTONE, 52, 52, field()))

    def test_whole_result_matches(self):
        state = sim.RaceState(SILVERSTONE, 52, 11, field(20, player=8))
        plans = [ONE_STOP, TWO_STOP, NO_STOP]
        rust = sim.simulate(state, plans, reference=0, runs=200, seed=3)
        with mock.patch.object(sim, 'f1_sim_core', None):
            reference = sim.simulate(state, plans, reference=0, runs=200, seed=3)
        self.assertEqual(rust.as_dict(), reference.as_dict())

    def test_whole_number_inputs(self):
        cars = [replace(c, pace_s=90, fuel_kg=60) for c in field()]
        self.check(sim.RaceState(SILVERSTONE, 52, 11, cars))

    def test_bad_arrays_are_refused(self):
        s = sim.RaceSimulator(sim.RaceState(SILVERSTONE, 52, 11, field()), runs=5, seed=1)
        good = s.noise
        s.noise = good[:, :-1]
        with self.assertRaisesRegex(ValueError, 'noise'):
            s._simulate(ONE_STOP)
        s.noise = np.asfortranarray(good)
        with self.assertRaisesRegex(ValueError, 'noise'):
            s._simulate(ONE_STOP)
        s.noise = good
        s.comp0[0] = 9
        with self.assertRaisesRegex(ValueError, 'comp0'):
            s._simulate(ONE_STOP)


if __name__ == '__main__':
    unittest.main()
