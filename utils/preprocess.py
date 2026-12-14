import numpy as np
from .utils import swap_left_right


def load_motion(file_path,
                min_length,
                swap=False):
    try:
        motion = np.load(file_path).astype(np.float32)
    except:
        print("error: ", file_path)
        return None, None
    
    # Reshape motion
    motion1 = motion[:, :22 * 3]
    motion2 = motion[:, 62 * 3:62 * 3 + 21 * 6]
    motion = np.concatenate([
        motion1,
        motion2,
    ], axis=1)

    # If the motion is to short, return none.
    if motion.shape[0] < min_length:
        return None, None

    # Swap
    if swap:
        motion_swap = swap_left_right(motion, 22)
    else:
        motion_swap = None
    
    return motion, motion_swap
