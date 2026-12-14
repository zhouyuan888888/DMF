import numpy as np

### CONSTANTS ###

HML_RAW_OFFSETS = np.array([
    [
        0,
        0,
        0,
    ],
    [
        1,
        0,
        0,
    ],
    [
        -1,
        0,
        0,
    ],
    [
        0,
        1,
        0,
    ],
    [
        0,
        -1,
        0,
    ],
    [
        0,
        -1,
        0,
    ],
    [
        0,
        1,
        0,
    ],
    [
        0,
        -1,
        0,
    ],
    [
        0,
        -1,
        0,
    ],
    [
        0,
        1,
        0,
    ],
    [
        0,
        0,
        1,
    ],
    [
        0,
        0,
        1,
    ],
    [
        0,
        1,
        0,
    ],
    [
        1,
        0,
        0,
    ],
    [
        -1,
        0,
        0,
    ],
    [
        0,
        0,
        1,
    ],
    [
        0,
        -1,
        0,
    ],
    [
        0,
        -1,
        0,
    ],
    [
        0,
        -1,
        0,
    ],
    [
        0,
        -1,
        0,
    ],
    [
        0,
        -1,
        0,
    ],
    [
        0,
        -1,
        0,
    ],
])
HML_KINEMATIC_CHAIN = [
    [
        0,
        2,
        5,
        8,
        11,
    ],
    [
        0,
        1,
        4,
        7,
        10,
    ],
    [
        0,
        3,
        6,
        9,
        12,
        15,
    ],
    [
        9,
        14,
        17,
        19,
        21,
    ],
    [
        9,
        13,
        16,
        18,
        20,
    ],
]
HML_JOINT_NAMES = [
    'pelvis',
    'left_hip',
    'right_hip',
    'spine1',
    'left_knee',
    'right_knee',
    'spine2',
    'left_ankle',
    'right_ankle',
    'spine3',
    'left_foot',
    'right_foot',
    'neck',
    'left_collar',
    'right_collar',
    'head',
    'left_shoulder',
    'right_shoulder',
    'left_elbow',
    'right_elbow',
    'left_wrist',
    'right_wrist',
]
NUM_HML_JOINTS = len(HML_JOINT_NAMES)  # 22 SMPLH body joints
HML_ROOT_BINARY = np.array([True] + [False] * (NUM_HML_JOINTS-1))
HML_ROOT_MASK = np.concatenate(([True]*(1+2+1),
                                HML_ROOT_BINARY[1:].repeat(3),
                                HML_ROOT_BINARY[1:].repeat(6),
                                HML_ROOT_BINARY.repeat(3),
                                [False] * 4))
HML_TRAJ_MASK = np.zeros_like(HML_ROOT_MASK)
HML_TRAJ_MASK[1:3] = True
L_IDX1, L_IDX2 = 5, 8 # Lower legs
FID_R, FID_L = [
    8,
    11,
], [
    7,
    10,
] # Right/Left foot
FACE_JOINT_INDX = [
    2,
    1,
    17,
    16,
] # Face direction, r_hip, l_hip, sdr_r, sdr_l
R_HIP, L_HIP = 2, 1 # l_hip, r_hip

### FUNCTIONS ###


