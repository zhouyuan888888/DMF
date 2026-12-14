import torch
from torch import nn

from utils.body_model import BodyModel
from utils.rotation_conversions import rotation_6d_to_axis_angle


def weighted_l1_loss_1d(pred,
                        target,
                        lengths,
                        weights=0.05):
    """L1 loss on [B, T, C] tensors; frames beyond `lengths` are down-weighted by `weights`."""
    B, T, C = pred.shape
    mask = (torch.arange(T, device=pred.device).view(1, T, 1) < lengths.view(B, 1, 1)).float()
    l1 = torch.abs(pred - target)
    valid = (l1 * mask).sum() / (mask.sum() * C)
    padded = (l1 * (1 - mask)).sum() / ((1 - mask).sum() * C + 1e-4)
    return valid + padded * weights


class SMPLXJointLoss(nn.Module):
    """L1 loss on SMPL-X body / hand joint positions obtained by forward kinematics (InterX)."""

    def __init__(self, bm_fname='./deps/body_models/smplx/neutral/model.npz'):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.bm = BodyModel(bm_fname=bm_fname)
        self.num_joints = 55
        self.num_joints_body = 22
        self.num_joints_hands = 30

    def _joints(self, motion):
        aa = rotation_6d_to_axis_angle(motion[:, :, :-1, :6]).reshape(-1,
                                                                      3 * self.num_joints)
        trans = motion[:, :, -1:, :3].reshape(-1, 3)
        return self.bm.forward(root_orient=aa[:, :3],
                               pose_body=aa[:, 3:3 * self.num_joints_body],
                               pose_hand=aa[:, -3 * self.num_joints_hands:],
                               trans=trans).Jtr

    def forward(self,
                motion1,
                motion2,
                lengths=None):
        """motion1, motion2: [B, T, 56, 6]; lengths: [B] valid frames (padding is masked out)."""
        j1, j2 = self._joints(motion1), self._joints(motion2)
        nb = self.num_joints_body
        if lengths is None:
            return {
                'body_loss': self.l1(j1[:, :nb], j2[:, :nb]),
                'hand_loss': self.l1(j1[:, nb:], j2[:, nb:]),
            }
        B, T = motion1.shape[:2]
        fmask = (torch.arange(T, device=motion1.device)[None] < lengths.view(B, 1)).reshape(B * T,
                                                                                            1,
                                                                                            1).float()
        body = (torch.abs(j1[:, :nb] - j2[:, :nb]) * fmask).sum() / (fmask.sum() * nb * 3 + 1e-4)
        nh = j1.shape[1] - nb
        hand = (torch.abs(j1[:, nb:] - j2[:, nb:]) * fmask).sum() / (fmask.sum() * nh * 3 + 1e-4)
        return {
            'body_loss': body,
            'hand_loss': hand,
        }
