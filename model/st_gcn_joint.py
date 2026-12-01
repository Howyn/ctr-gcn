"""ST-GCN spatial partition and ten blocks for the matched NTU Joint comparison."""

import numpy as np
import torch
from torch import nn

from graph import ntu_rgb_d
from graph.tools import edge2mat, normalize_digraph


def spatial_adjacency():
    joints = ntu_rgb_d.num_node
    edges = edge2mat(ntu_rgb_d.neighbor, joints).astype(bool)
    self_edges = np.eye(joints, dtype=bool)
    normalized = normalize_digraph((edges | self_edges).astype(np.float32))
    # Match ST-GCN's max_hop=1 and its NTU center joint (one-based 21).
    distance = np.where(edges[:, 20], 1.0, np.inf)
    distance[20] = 0.0
    outward = distance[:, None] < distance[None, :]
    return np.stack((normalized * self_edges, normalized * (edges & ~outward),
                     normalized * (edges & outward)))


class Block(nn.Module):
    def __init__(self, in_channels, out_channels, partitions, stride, first, dropout):
        super().__init__()
        self.spatial = nn.Conv2d(in_channels, out_channels * partitions, 1)
        self.temporal = nn.Sequential(
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, (9, 1), (stride, 1), (4, 0)),
            nn.BatchNorm2d(out_channels), nn.Dropout(dropout),
        )
        if first:
            self.residual = None
        elif in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x, adjacency):
        residual = 0 if self.residual is None else self.residual(x)
        features = self.spatial(x).unflatten(1, (adjacency.shape[0], -1))
        features = torch.einsum('nkctv,kvw->nctw', features, adjacency)
        return self.activation(self.temporal(features) + residual)


class Model(nn.Module):
    def __init__(self, num_class=60, in_channels=3, dropout=0.5):
        super().__init__()
        self.register_buffer('adjacency', torch.tensor(spatial_adjacency(), dtype=torch.float32))
        partitions, joints, _ = self.adjacency.shape
        self.input_norm = nn.BatchNorm1d(joints * in_channels)
        widths = (in_channels, 64, 64, 64, 64, 128, 128, 128, 256, 256, 256)
        strides = (1, 1, 1, 1, 2, 1, 1, 2, 1, 1)
        self.blocks = nn.ModuleList(
            Block(in_width, out_width, partitions, stride, i == 0, dropout if i else 0.0)
            for i, (in_width, out_width, stride) in enumerate(zip(widths, widths[1:], strides))
        )
        self.edge_importance = nn.ParameterList(
            nn.Parameter(torch.ones_like(self.adjacency)) for _ in self.blocks
        )
        self.classifier = nn.Conv2d(256, num_class, 1)

    def forward(self, x):
        batch, channels, frames, joints, people = x.shape
        x = x.permute(0, 4, 3, 1, 2).reshape(batch * people, joints * channels, frames)
        x = self.input_norm(x).reshape(batch * people, joints, channels, frames)
        x = x.permute(0, 2, 3, 1).contiguous()
        for block, importance in zip(self.blocks, self.edge_importance):
            x = block(x, self.adjacency * importance)
        x = x.mean(dim=(2, 3)).reshape(batch, people, -1).mean(dim=1)
        return self.classifier(x[:, :, None, None]).flatten(1)
