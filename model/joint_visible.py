"""Middle-stage spatial Mamba over the observed NTU joints, then temporal Mamba."""
import torch
from torch import nn
from torch.nn import functional as F

from graph.ntu_rgb_d import inward
from model.joint_asu import Model as Backbone, joint_scan
from model.mamba_frame_state import prepare_scan


def tree_order():
    adjacency = [[] for _ in range(25)]
    for u, v in inward:
        adjacency[u].append(v)
        adjacency[v].append(u)
    order = []

    def visit(node):
        order.append(node)
        for other in sorted(adjacency[node]):
            if other not in order:
                visit(other)

    visit(20)  # joint 21, spine shoulder
    if len(order) != 25 or len(inward) != 24:
        raise ValueError('Expected the connected NTU tree.')
    return torch.tensor(order, dtype=torch.long)


def observed(x):
    """B,C,T,V,M -> (B*M),V. No access to synthetic occlusion labels."""
    return x.ne(0).any(dim=(1, 2)).transpose(1, 2).reshape(-1, x.size(3))


class Matched(Backbone):
    """Mask the same two locations with no extra spatial branch."""
    def __init__(self, num_class=60):
        super().__init__(num_class)
        self.consistency.requires_grad_(False)

    def encode(self, x, *, filter_sources=False):
        n, _, t, v, people = x.shape
        visible = observed(x)
        # Completely empty people retain the original matched treatment.
        sources = visible | ~visible.any(1, keepdim=True) if filter_sources else None
        y = self.input_bn(x.permute(0, 4, 3, 1, 2).reshape(n, -1, t))
        y = y.view(n * people, v, 3, t).permute(0, 2, 3, 1).contiguous()
        y = self.blocks[0](y, None, False, None, source_mask=sources)
        return self.blocks[1].spatial(F.avg_pool2d(y, (2, 1)), source_mask=sources), visible

    def masked_logits(self, x, *, filter_sources=False, empty_only=False):
        y, visible = self.encode(x, filter_sources=filter_sources)
        if empty_only:
            visible = visible.any(1, keepdim=True).expand_as(visible)
        return self.finish(y, visible, x.size(-1), compact=False)[0]

    def spatial_scan(self, x, visible, compact):
        return x * visible[:, None, :, None]

    def finish(self, y, visible, people, compact=False):
        middle = self.blocks[1]
        b, c, steps, v = y.shape
        y = self.spatial_scan(y.permute(0, 2, 3, 1), visible, compact)
        tokens = y.transpose(1, 2).reshape(b * v, steps, c)
        m = middle.mamba
        temporal = joint_scan(m, prepare_scan(m, middle.norm(tokens)), None)
        y = (tokens + temporal).view(b, v, steps, c).permute(0, 3, 2, 1).contiguous()
        y = F.silu(middle.bn(y)) * visible[:, None, None, :]
        y = self.blocks[2](F.avg_pool2d(y, (2, 1)), None, False, None)
        logits = self.fc(y.mean((2, 3)).reshape(b // people, people, -1).mean(1))
        return logits, y

    def forward(self, x, mode='matched'):
        if mode != 'matched':
            raise ValueError(mode)
        return self.finish(*self.encode(x), x.size(-1))[0]


class Model(Matched):
    def __init__(self, num_class=60):
        from mamba_ssm import Mamba
        super().__init__(num_class)
        self.register_buffer('order', tree_order())
        self.spatial_norm = nn.LayerNorm(96)
        self.spatial_mamba = Mamba(d_model=96, d_state=16, d_conv=4, expand=1,
                                   use_fast_path=False)

    def indices(self, visible, compact):
        order = self.order.expand(len(visible), -1)
        if not compact:
            return order, order.flip(1)
        # In BOTH directions put missing joints last. Causal conv and recurrence
        # cannot propagate trailing padding back into the visible prefix.
        def pack(sequence):
            rank = torch.arange(sequence.size(1), device=sequence.device)
            key = rank + sequence.size(1) * (~visible.gather(1, sequence)).long()
            return sequence.gather(1, key.argsort(1))
        return pack(order), pack(order.flip(1))

    def spatial_scan(self, x, visible, compact):
        # x: people x time x joints x channels. State resets every frame/person.
        mask = visible[:, None, :, None]
        h = self.spatial_norm(x) * mask
        indices = [idx[:, None, :, None].expand_as(h)
                   for idx in self.indices(visible, compact)]
        seq = torch.cat([h.gather(2, idx) for idx in indices], dim=0)
        m = self.spatial_mamba
        result = joint_scan(m, prepare_scan(m, seq.flatten(0, 1)), None).view_as(seq)
        fwd, rev = (torch.zeros_like(y).scatter(2, idx, y)
                    for idx, y in zip(indices, result.chunk(2, dim=0)))
        return (x + .5 * (fwd + rev)) * mask

    def forward(self, x, mode='visible'):
        if mode not in ('fixed', 'visible'):
            raise ValueError(mode)
        return self.finish(*self.encode(x), x.size(-1), compact=mode == 'visible')[0]
