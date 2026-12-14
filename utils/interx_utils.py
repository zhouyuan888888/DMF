import numpy as np
import torch


class InterxNormalizerTorch():
    def __init__(self):
        mean = np.load("./data/stats/global_mean.npy")
        std = np.load("./data/stats/global_std.npy")

        self.motion_mean = torch.from_numpy(mean).float()
        self.motion_std = torch.from_numpy(std).float()


    def forward(self, x):
        device = x.device
        x = x.clone()
        x = (x - self.motion_mean.to(device)) / self.motion_std.to(device)
        return x

    def backward(self,
                 x,
                 global_rt=False):
        device = x.device
        x = x.clone()
        x = x * self.motion_std.to(device) + self.motion_mean.to(device)
        return x
    

