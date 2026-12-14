# -*- coding: utf-8 -*-
#
# Copyright (C) 2019 Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG),
# acting on behalf of its Max Planck Institute for Intelligent Systems and the
# Max Planck Institute for Biological Cybernetics. All rights reserved.
#
# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is holder of all proprietary rights
# on this computer program. You can only use this computer program if you have closed a license agreement
# with MPG or you get the right to use the computer program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and liable to prosecution.
# Contact: ps-license@tuebingen.mpg.de
#
#
# If you use this code in a research publication please consider citing the following:
#
# Expressive Body Capture: 3D Hands, Face, and Body from a Single Image <https://arxiv.org/abs/1904.05866>
#
#
# Code Developed by:
# Vassilis Choutas <https://vchoutas.github.io/>
#

from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import torch
import torch.nn.functional as F


def lbs(betas,
        pose,
        v_template,
        shapedirs,
        posedirs,
        J_regressor,
        parents,
        lbs_weights,
        joints = None,
        pose2rot=True,
        v_shaped=None,
        dtype=torch.float32):
    batch_size = max(betas.shape[0], pose.shape[0])
    device = betas.device

    # Add shape contribution
    if v_shaped is None:
        v_shaped = v_template + blend_shapes(betas, shapedirs)

    if joints is not None:
        J = joints
    else:
        J = vertices2joints(J_regressor, v_shaped)

    ident = torch.eye(3, dtype=dtype, device=device)
    if pose2rot:
        rot_mats = batch_rodrigues(
            pose.view(-1, 3), dtype=dtype).view([
                batch_size,
                -1,
                3,
                3,
            ])

        pose_feature = (rot_mats[:, 1:, :, :] - ident).view([
            batch_size,
            -1,
        ])
        # (N x P) x (P, V * 3) -> N x V x 3
        pose_offsets = torch.matmul(pose_feature, posedirs).view(batch_size, -1, 3)
    else:
        pose_feature = pose[:, 1:].view(batch_size, -1, 3, 3) - ident
        rot_mats = pose.view(batch_size, -1, 3, 3)

        pose_offsets = torch.matmul(pose_feature.view(batch_size, -1),
                                    posedirs).view(batch_size, -1, 3)

    v_posed = pose_offsets + v_shaped
    # 4. Get the global joint location
    J_transformed, A = batch_rigid_transform(rot_mats, J, parents, dtype=dtype)

    W = lbs_weights.unsqueeze(dim=0).expand([
        batch_size,
        -1,
        -1,
    ])
    # (N x V x (J + 1)) x (N x (J + 1) x 16)
    num_joints = J_regressor.shape[0]
    T = torch.matmul(W, A.view(batch_size, num_joints, 16)) \
        .view(batch_size, -1, 4, 4)

    homogen_coord = torch.ones([
        batch_size,
        v_posed.shape[1],
        1,
    ],
                               dtype=dtype, device=device)
    v_posed_homo = torch.cat([
        v_posed,
        homogen_coord,
    ], dim=2)
    v_homo = torch.matmul(T, torch.unsqueeze(v_posed_homo, dim=-1))

    verts = v_homo[:, :, :3, 0]

    return verts, J_transformed


def vertices2joints(J_regressor,
                    vertices):
    return torch.einsum('bik,ji->bjk', [
        vertices,
        J_regressor,
    ])


def blend_shapes(betas,
                 shape_disps):
    #print(betas.device,shape_disps.device)
    blend_shape = torch.einsum('bl,mkl->bmk', [
        betas,
        shape_disps,
    ])
    return blend_shape


def batch_rodrigues(rot_vecs,
                    epsilon=1e-8,
                    dtype=torch.float32):
    batch_size = rot_vecs.shape[0]
    device = rot_vecs.device

    angle = torch.norm(rot_vecs + 1e-8, dim=1, keepdim=True)
    rot_dir = rot_vecs / angle

    cos = torch.unsqueeze(torch.cos(angle), dim=1)
    sin = torch.unsqueeze(torch.sin(angle), dim=1)

    # Bx1 arrays
    rx, ry, rz = torch.split(rot_dir, 1, dim=1)
    K = torch.zeros((batch_size, 3, 3), dtype=dtype, device=device)

    zeros = torch.zeros((batch_size, 1), dtype=dtype, device=device)
    K = torch.cat([
        zeros,
        -rz,
        ry,
        rz,
        zeros,
        -rx,
        -ry,
        rx,
        zeros,
    ], dim=1) \
        .view((batch_size, 3, 3))

    ident = torch.eye(3, dtype=dtype, device=device).unsqueeze(dim=0)
    rot_mat = ident + sin * K + (1 - cos) * torch.bmm(K, K)
    return rot_mat


def transform_mat(R,
                  t):
    # No padding left or right, only add an extra row
    return torch.cat([
        F.pad(R, [
            0,
            0,
            0,
            1,
        ]),
        F.pad(t, [
            0,
            0,
            0,
            1,
        ], value=1),
    ], dim=2)


def batch_rigid_transform(rot_mats,
                          joints,
                          parents,
                          dtype=torch.float32):
    joints = torch.unsqueeze(joints, dim=-1)

    rel_joints = joints.clone()
    rel_joints[:, 1:] -= joints[:, parents[1:]]

    transforms_mat = transform_mat(
        rot_mats.reshape(-1, 3, 3),
        rel_joints.reshape(-1, 3, 1)).reshape(-1, joints.shape[1], 4, 4)

    transform_chain = [transforms_mat[:, 0]]
    for i in range(1, parents.shape[0]):
        curr_res = torch.matmul(transform_chain[parents[i]],
                                transforms_mat[:, i])
        transform_chain.append(curr_res)

    transforms = torch.stack(transform_chain, dim=1)

    # The last column of the transformations contains the posed joints
    posed_joints = transforms[:, :, :3, 3]

    # The last column of the transformations contains the posed joints
    posed_joints = transforms[:, :, :3, 3]

    joints_homogen = F.pad(joints, [
        0,
        0,
        0,
        1,
    ])

    rel_transforms = transforms - F.pad(
        torch.matmul(transforms, joints_homogen), [
            3,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ])

    return posed_joints, rel_transforms
