"""
FovealVectorBrain CSNN (unchanged architecture).

Implemented with snnTorch (snn.Leaky, surrogate.fast_sigmoid), NOT
SpikingJelly as the dissertation states; cite snnTorch (Eshraghian et al.,
Proc. IEEE 2023). With padding=1 the feature maps are 64 -> 31 -> 15, then
AdaptiveAvgPool2d resamples 15x15 -> 8x8 (Fig 3.10 says 32 and 16).
Parameter count: 276,178.
"""
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class FovealVectorBrain(nn.Module):
    def __init__(self):
        super().__init__()
        beta = 0.9
        spike_grad = surrogate.fast_sigmoid()
        self.conv1 = nn.Conv2d(2, 16, kernel_size=5, stride=2, padding=1)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=1)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc_out = nn.Linear(128, 2)       # linear readout, no LIF

    def forward(self, x):
        # x: [batch, time, channels, H, W]
        mem1, mem2, mem3 = self.lif1.init_leaky(), self.lif2.init_leaky(), self.lif3.init_leaky()
        outputs = []
        for t in range(x.size(1)):
            spk1, mem1 = self.lif1(self.conv1(x[:, t]), mem1)
            spk2, mem2 = self.lif2(self.conv2(spk1), mem2)
            spk3, mem3 = self.lif3(self.fc1(self.flatten(self.pool(spk2))), mem3)
            outputs.append(self.fc_out(spk3))
        return torch.stack(outputs).mean(dim=0)
