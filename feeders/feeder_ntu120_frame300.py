"""Read NTU120 X-Set directly from the uncompressed Frame300 X-Sub archive."""

from functools import lru_cache
from pathlib import Path
import struct
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from data.ntu120.seq_transformation import get_indices
from feeders.feeder_ntu_frame300 import ALIGNED_FRAMES, Feeder as Frame300Feeder


STATS = Path(__file__).resolve().parents[1] / 'data/ntu120/statistics'
SPLIT_SIZES = {'train': 54468, 'test': 59477}
XSUB_SIZES = (63026, 50919)
NUM_CLASSES = 120


@lru_cache(maxsize=1)
def split_indices():
    names = np.asarray((STATS / 'skes_available_name.txt').read_text().split())
    performers = np.loadtxt(STATS / 'performer.txt', dtype=int)
    setups = np.loadtxt(STATS / 'setup.txt', dtype=int)
    labels = np.loadtxt(STATS / 'label.txt', dtype=int) - 1
    expected = np.array([(int(name[9:12]), int(name[1:4]), int(name[-3:]) - 1) for name in names])
    np.testing.assert_array_equal(np.column_stack((performers, setups, labels)), expected)
    source = get_indices(performers, setups, 'CSub')
    target = get_indices(performers, setups, 'CSet')
    if (tuple(map(len, source)) != XSUB_SIZES or tuple(map(len, target)) != tuple(SPLIT_SIZES.values())
            or len(np.unique(np.concatenate(source))) != len(names)
            or len(np.unique(np.concatenate(target))) != len(names)):
        raise ValueError('Unexpected NTU120 sample lists.')
    source_row = np.argsort(np.concatenate(source))
    return names, labels, source, target, source_row


def mapped_member(archive, member_name, expected_shape):
    member = archive.getinfo(member_name)
    if member.compress_type != ZIP_STORED:
        raise ValueError(f'{member_name} must use the uncompressed archive from prepare_ntu120.py.')
    with archive.open(member) as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f'Unsupported NPY header {version}: {member_name}')
        header_size = stream.tell()
    if (shape != expected_shape or fortran or dtype != np.dtype('<f4')
            or member.file_size != header_size + int(np.prod(shape)) * dtype.itemsize):
        raise ValueError(f'Unexpected NTU120 coordinates: {member_name}')
    with open(archive.filename, 'rb') as stream:
        stream.seek(member.header_offset)
        header = stream.read(30)
    if len(header) != 30 or header[:4] != b'PK\x03\x04':
        raise ValueError(f'Invalid local ZIP header: {member_name}')
    name_size, extra_size = struct.unpack_from('<HH', header, 26)
    offset = member.header_offset + 30 + name_size + extra_size + header_size
    return np.memmap(archive.filename, dtype=dtype, mode='r', offset=offset, shape=shape)


def source_coordinates(path, labels, source):
    coordinates = []
    with ZipFile(path) as archive:
        for subset, indices in zip(('train', 'test'), source):
            with archive.open(f'y_{subset}.npy') as stream:
                saved = np.lib.format.read_array(stream, allow_pickle=False)
            if saved.shape != (len(indices), NUM_CLASSES):
                raise ValueError(f'Unexpected NTU120 labels: {subset}')
            np.testing.assert_array_equal(saved, np.eye(NUM_CLASSES, dtype=saved.dtype)[labels[indices]],
                                          err_msg=f'X-Sub {subset} labels do not match the official archive order.')
            coordinates.append(mapped_member(archive, f'x_{subset}.npy', (len(indices), ALIGNED_FRAMES, 150)))
    return tuple(coordinates)


class Feeder(Frame300Feeder):
    def load_data(self):
        if self.split not in SPLIT_SIZES:
            raise ValueError(f'Unknown NTU120 X-Set split: {self.split}')
        names, labels, source, target, source_row = split_indices()
        selected = target[self.split == 'test']
        self.label = labels[selected]
        self.sample_name = names[selected]
        self.source_rows = source_row[selected]
        self.coordinates = source_coordinates(self.data_path, labels, source)

    def raw_sample(self, index):
        row = self.source_rows[index]
        if row < len(self.coordinates[0]):
            xyz = self.coordinates[0][row]
        else:
            xyz = self.coordinates[1][row - len(self.coordinates[0])]
        return xyz.reshape(ALIGNED_FRAMES, 2, 25, 3).transpose(3, 0, 2, 1)
