import torch, torch.nn as nn, torch.nn.functional as F

class NetVLADAdapter(nn.Module):

    def __init__(self, C=768, K=4):
        super().__init__()
        self.K, self.C = (K, C)
        self.out_dim = K * C
        self.centers = nn.Parameter(torch.randn(K, C) * 0.01)
        self.assign = nn.Conv3d(C, K, 1)

    def forward(self, bn, **_):
        B, C, D, H, W = bn.shape
        sa = torch.softmax(self.assign(bn.float()), dim=1).view(B, self.K, -1).permute(0, 2, 1)
        bv = bn.float().view(B, C, -1).permute(0, 2, 1)
        vlad = [(sa[:, :, k:k + 1] * (bv - self.centers[k])).sum(1) for k in range(self.K)]
        return F.normalize(torch.cat(vlad, dim=1), p=2, dim=1)
