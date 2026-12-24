import unittest

import numpy as np

from tools.run_frame300_window_check import choose, report


class WindowCheck(unittest.TestCase):
    def setUp(self):
        self.r = dict(label=np.array([1, 1, 0, 0]), gate=np.array([0., 1., 0., 0.]),
                      filled=np.array([True, False, True, True]),
                      pred=np.array([[0, 1, 1], [0, 0, 1], [0, 1, 1], [1, 0, 0]]))

    def test_examples_not_ranked(self):
        self.assertEqual(choose(self.r), [('MRC correction', 0, 2), ('VSM correction', 1, 1),
                                          ('Failure', 2, 1)])
        self.r['gate'][:] = .5
        self.assertEqual(choose(self.r), [('Failure', 2, 1)])

    def test_matched_denominator(self):
        row = report(30, 'aligned', self.r, np.array([True, True, False, False]), 'paired')
        self.assertEqual((row['n'], row['excluded'], row['active']), (2, 2, 1))
        self.assertEqual((row['li'], row['mrc'], row['full']), (0, 50, 100))
        self.assertEqual((row['fixed'], row['broken']), (2, 0))

    def test_no_wrap_or_repeated_observations(self):
        from feeders.feeder_ntu_frame300 import visible_evidence_features
        raw = np.zeros((3, 300, 25, 2), dtype=np.float32)
        raw[:, :60, :, 0] = np.arange(1, 61)[None, :, None]
        data, repaired, seen, gate = visible_evidence_features(raw, 10, 30, original_window=True)
        self.assertEqual((seen.sum(), repaired.sum(), gate), (30, 150, 0))
        np.testing.assert_allclose(data[0, :60, 0, 0], np.arange(1, 61))
        data, repaired, seen, gate = visible_evidence_features(raw, 30, 30, original_window=True)
        self.assertEqual((seen.sum(), repaired.sum(), gate), (30, 0, 1))
        self.assertFalse(data[0, 30:60].any())
        with self.assertRaises(ValueError):
            visible_evidence_features(raw, 31, 30, original_window=True)
