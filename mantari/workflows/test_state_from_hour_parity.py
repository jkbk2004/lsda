import numpy as np

f01 = np.load("pred_f01.npy")
f02 = np.load("pred_f02.npy")
f03 = np.load("pred_f03.npy")

print()
print("F01")

print(
    np.mean(f01),
    np.std(f01),
)

print()
print("F02")

print(
    np.mean(f02),
    np.std(f02),
)

print()
print("F03")

print(
    np.mean(f03),
    np.std(f03),
)
