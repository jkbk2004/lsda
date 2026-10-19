# test_forcing_debug.py

import numpy as np

f01 = np.load("input_debug/tf_input_f01.npy")
f02 = np.load("input_debug/tf_input_f02.npy")
f03 = np.load("input_debug/tf_input_f03.npy")

for c in [158,159,160,161]:

    print()
    print("=" * 60)
    print("CHANNEL", c)
    print("=" * 60)

    print(
        "F01",
        f01[0,0,0,c]
    )

    print(
        "F02",
        f02[0,0,0,c]
    )

    print(
        "F03",
        f03[0,0,0,c]
    )
