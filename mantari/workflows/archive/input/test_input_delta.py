import numpy as np

f01 = np.load(
    "input_debug/tf_input_f01.npy"
)

f02 = np.load(
    "input_debug/tf_input_f02.npy"
)

d = f02 - f01

print()
print("GLOBAL")

print(
    "RMSE =",
    np.sqrt(np.mean(d**2))
)

print(
    "MAX =",
    np.max(np.abs(d))
)

print()
print("TOP CHANNELS")

errs = []

for c in range(d.shape[-1]):

    err = np.max(
        np.abs(d[..., c])
    )

    errs.append(
        (err, c)
    )

errs.sort(
    reverse=True
)

for err, c in errs[:50]:

    print(
        f"{c:3d}",
        err
    )
