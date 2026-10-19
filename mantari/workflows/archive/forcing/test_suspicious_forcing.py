# test_suspicious_forcing.py

import numpy as np

x1 = np.load("input_debug/tf_input_f01.npy")
x2 = np.load("input_debug/tf_input_f02.npy")
x3 = np.load("input_debug/tf_input_f03.npy")

for c in [158, 159, 160, 161]:

    print()
    print("=" * 60)
    print("CHANNEL", c)
    print("=" * 60)

    print(
        "F01 min/max",
        np.min(x1[..., c]),
        np.max(x1[..., c]),
    )

    print(
        "F02 min/max",
        np.min(x2[..., c]),
        np.max(x2[..., c]),
    )

    print(
        "F03 min/max",
        np.min(x3[..., c]),
        np.max(x3[..., c]),
    )
