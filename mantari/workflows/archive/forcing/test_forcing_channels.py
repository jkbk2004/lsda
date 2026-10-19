# test_forcing_channels.py

import numpy as np

x1 = np.load("input_debug/tf_input_f01.npy")
x2 = np.load("input_debug/tf_input_f02.npy")
x3 = np.load("input_debug/tf_input_f03.npy")

for c in range(138, 180):

    d12 = np.max(np.abs(x2[..., c] - x1[..., c]))
    d23 = np.max(np.abs(x3[..., c] - x2[..., c]))

    print(
        f"{c:3d} "
        f"F01->F02={d12:10.6f} "
        f"F02->F03={d23:10.6f}"
    )
