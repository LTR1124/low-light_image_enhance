import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ==================== 原始 FCANet ====================
def get_freq_indices(method):
    assert method in ['top1','top2','top4','top8','top16','top32',
                      'bot1','bot2','bot4','bot8','bot16','bot32',
                      'low1','low2','low4','low8','low16','low32']
    num_freq = int(method[3:])
    if 'low' in method:
        all_low_indices_x = [0,0,1,1,0,2,2,1,2,0,3,4,0,1,3,0,1,2,3,4,5,0,1,2,3,4,5,6,1,2,3,4]
        all_low_indices_y = [0,1,0,1,2,0,1,2,2,3,0,0,4,3,1,5,4,3,2,1,0,6,5,4,3,2,1,0,6,5,4,3]
        mapper_x = all_low_indices_x[:num_freq]
        mapper_y = all_low_indices_y[:num_freq]
    else:
        raise NotImplementedError
    return mapper_x, mapper_y

class MultiSpectralAttentionLayer(nn.Module):
    def __init__(self, channel, dct_h, dct_w, reduction=16, freq_sel_method='low8'):
        super().__init__()
        self.dct_layer = MultiSpectralDCTLayer(dct_h, dct_w, *get_freq_indices(freq_sel_method), channel)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        n, c, h, w = x.shape
        x_pooled = F.adaptive_avg_pool2d(x, (16, 16))
        y = self.dct_layer(x_pooled)
        y = self.fc(y).view(n, c, 1, 1)
        return x * y

class MultiSpectralDCTLayer(nn.Module):
    def __init__(self, h, w, mapper_x, mapper_y, channel):
        super().__init__()
        self.register_buffer('weight', self.get_dct_filter(h, w, mapper_x, mapper_y, channel))

    def get_dct_filter(self, h, w, mapper_x, mapper_y, channel):
        dct_filter = torch.zeros(channel, h, w)
        c_part = channel // len(mapper_x)
        for i, (u, v) in enumerate(zip(mapper_x, mapper_y)):
            for t_x in range(h):
                for t_y in range(w):
                    dct_filter[i * c_part:(i + 1) * c_part, t_x, t_y] = \
                        math.cos(math.pi * u * (t_x + 0.5) / h) * math.cos(math.pi * v * (t_y + 0.5) / w)
        return dct_filter

    def forward(self, x):
        return torch.sum(x * self.weight, dim=(2, 3))

# ==================== 方向感知CoordAtt ====================
class DirCoordAtt(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.horiz = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.vert = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)
        self.diag = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        attn = self.sig(self.horiz(x) + self.vert(x) + self.diag(x))
        return x * attn

# ==================== NLEEM ====================
class NLEEM(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.freq = MultiSpectralAttentionLayer(dim, 16, 16, freq_sel_method='low8')
        self.dir_coord = DirCoordAtt(dim)
        self.edge_head = nn.Conv2d(dim, 1, 1)

    def forward(self, x, edge_gt=None):
        x = self.freq(x)
        x = self.dir_coord(x)
        if self.training and edge_gt is not None:
            edge_pred = self.edge_head(x)
            loss = F.binary_cross_entropy_with_logits(edge_pred, edge_gt)
            return x, loss
        return x

# ==================== 测试 ====================
if __name__ == '__main__':
    x = torch.randn(1, 64, 128, 128)
    edge_gt = torch.randn(1, 1, 128, 128).sigmoid()
    model = NLEEM(64)
    out = model(x, edge_gt)
    print("NLEEM output shape:", out[0].shape if isinstance(out, tuple) else out.shape)