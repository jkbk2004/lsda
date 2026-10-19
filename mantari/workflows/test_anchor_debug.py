# test_anchor_debug.py

import numpy as np

a1 = np.load("input_debug/tf_anchor_f01.npy")
a2 = np.load("input_debug/tf_anchor_f02.npy")
a3 = np.load("input_debug/tf_anchor_f03.npy")

print("F01-F02 max diff")
print(np.max(np.abs(a1 - a2)))

print("F02-F03 max diff")
print(np.max(np.abs(a2 - a3)))

print("F01-F03 max diff")
print(np.max(np.abs(a1 - a3)))
