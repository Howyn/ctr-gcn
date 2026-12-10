from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from feeders import feeder_ntu120_frame300 as xset


class NTU120Frame300Tests(unittest.TestCase):
    def test_official_xset_contains_each_sample_once(self):
        names, _, source, target, source_rows = xset.split_indices()
        np.testing.assert_array_equal(np.concatenate(source)[source_rows], np.arange(len(names)))
        for indices, expected_parity in zip(target, (0, 1)):
            self.assertTrue(all(int(name[1:4]) % 2 == expected_parity for name in names[indices]))

    def test_archive_is_mapped_and_repartitioned_without_copying_coordinates(self):
        names = np.array(['even_train', 'odd_train', 'even_test', 'odd_test'])
        labels = np.array([59, 1, 119, 3])
        source = (np.array([0, 1]), np.array([2, 3]))
        target = (np.array([0, 2]), np.array([1, 3]))
        plan = names, labels, source, target, np.arange(4)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'archive.npz'
            with ZipFile(path, 'w') as archive:
                for split, indices in zip(('train', 'test'), source):
                    data = np.zeros((2, 300, 150), dtype='<f4')
                    data[:, :2, :75] = indices[:, None, None] + 1
                    with archive.open(f'x_{split}.npy', 'w', force_zip64=True) as stream:
                        np.save(stream, data, allow_pickle=False)
                    with archive.open(f'y_{split}.npy', 'w') as stream:
                        np.save(stream, np.eye(120)[labels[indices]], allow_pickle=False)

            with patch.object(xset, 'split_indices', return_value=plan):
                for split, indices in zip(('train', 'test'), target):
                    feeder = xset.Feeder(path, split)
                    np.testing.assert_array_equal(feeder.sample_name, names[indices])
                    np.testing.assert_array_equal(feeder.label, labels[indices])
                    self.assertTrue(all(isinstance(x, np.memmap) for x in feeder.coordinates))
                    for index, source_index in enumerate(indices):
                        raw = feeder.raw_sample(index)
                        self.assertEqual(raw.shape, (3, 300, 25, 2))
                        np.testing.assert_array_equal(raw[:, :2, :, 0], source_index + 1)
                        features, label, _ = feeder[index]
                        self.assertEqual(features.shape, (9, 300, 25, 2))
                        self.assertEqual(label, labels[source_index])
                    del feeder, raw


if __name__ == '__main__':
    unittest.main()
