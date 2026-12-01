import numpy as np

from torch.utils.data import Dataset

from feeders import tools
from feeders.joint_mask import mask_training_joints


def development_split(labels):
    rng = np.random.default_rng(2026)
    validation = np.zeros(len(labels), dtype=bool)
    for action in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == action))
        validation[indices[:max(1, round(0.1 * len(indices)))]] = True
    return np.flatnonzero(~validation), np.flatnonzero(validation)


class Feeder(Dataset):
    def __init__(self, data_path, label_path=None, p_interval=1, split='train', random_choose=False, random_shift=False,
                 random_move=False, random_rot=False, window_size=-1, normalization=False, debug=False, use_mmap=False,
                 bone=False, vel=False, joint_mask_prob=0.0, joint_mask_max=5):
        """
        :param data_path:
        :param label_path:
        :param split: training set or test set
        :param random_choose: If true, randomly choose a portion of the input sequence
        :param random_shift: If true, randomly pad zeros at the begining or end of sequence
        :param random_move:
        :param random_rot: rotate skeleton around xyz axis
        :param window_size: The length of the output sequence
        :param normalization: If true, normalize input sequence
        :param debug: If true, only use the first 100 samples
        :param use_mmap: If true, use mmap mode to load data, which can save the running memory
        :param bone: use bone modality or not
        :param vel: use motion modality or not
        :param only_label: only load label for ensemble score compute
        """

        if not 0 <= joint_mask_prob <= 1 or not 1 <= joint_mask_max <= 25:
            raise ValueError('Invalid training joint-mask settings.')
        if joint_mask_prob > 0 and (split != 'train' or bone or vel):
            raise ValueError('Joint masking augmentation is supported only for Joint training.')
        self.joint_mask_prob = joint_mask_prob
        self.joint_mask_max = joint_mask_max
        self.debug = debug
        self.data_path = data_path
        self.label_path = label_path
        self.split = split
        self.random_choose = random_choose
        self.random_shift = random_shift
        self.random_move = random_move
        self.window_size = window_size
        self.normalization = normalization
        self.use_mmap = use_mmap
        self.p_interval = p_interval
        self.random_rot = random_rot
        self.bone = bone
        self.vel = vel
        self.load_data()
        if normalization:
            self.get_mean_map()

    def load_data(self):
        # data: N C V T M
        if self.split not in ('train', 'test', 'development', 'validation'):
            raise ValueError(f'Unknown NTU split: {self.split}')
        source = 'test' if self.split == 'test' else 'train'
        with np.load(self.data_path) as npz_data:
            self.data = npz_data[f'x_{source}']
            labels = np.where(npz_data[f'y_{source}'] > 0)[1]
        if self.split in ('development', 'validation'):
            development, validation = development_split(labels)
            self.indices = development if self.split == 'development' else validation
        else:
            self.indices = np.arange(len(labels))
        self.label = labels[self.indices]
        self.sample_name = [f'{source}_{i}' for i in self.indices]
        N, T, _ = self.data.shape
        self.data = self.data.reshape((N, T, 2, 25, 3)).transpose(0, 4, 1, 3, 2)

    def get_mean_map(self):
        data = self.data
        N, C, T, V, M = data.shape
        self.mean_map = data.mean(axis=2, keepdims=True).mean(axis=4, keepdims=True).mean(axis=0)
        self.std_map = data.transpose((0, 2, 4, 1, 3)).reshape((N * T * M, C * V)).std(axis=0).reshape((C, 1, V, 1))

    def __len__(self):
        return len(self.label)

    def __iter__(self):
        return self

    def __getitem__(self, index):
        data_numpy = self.raw_sample(index)
        label = self.label[index]
        data_numpy = np.array(data_numpy)
        valid_frame_num = np.sum(data_numpy.sum(0).sum(-1).sum(-1) != 0)
        # reshape Tx(MVC) to CTVM
        data_numpy = tools.valid_crop_resize(data_numpy, valid_frame_num, self.p_interval, self.window_size)
        if self.random_rot:
            data_numpy = tools.random_rot(data_numpy)
        if self.bone:
            from .bone_pairs import ntu_pairs
            bone_data_numpy = np.zeros_like(data_numpy)
            for v1, v2 in ntu_pairs:
                bone_data_numpy[:, :, v1 - 1] = data_numpy[:, :, v1 - 1] - data_numpy[:, :, v2 - 1]
            data_numpy = bone_data_numpy
        if self.vel:
            data_numpy[:, :-1] = data_numpy[:, 1:] - data_numpy[:, :-1]
            data_numpy[:, -1] = 0

        if self.joint_mask_prob > 0:
            data_numpy = mask_training_joints(data_numpy, self.joint_mask_prob, self.joint_mask_max)
        return data_numpy, label, index

    def raw_sample(self, index):
        return self.data[self.indices[index]]

    def top_k(self, score, top_k):
        rank = score.argsort()
        hit_top_k = [l in rank[i, -top_k:] for i, l in enumerate(self.label)]
        return sum(hit_top_k) * 1.0 / len(hit_top_k)


def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod
