import numpy as np


def compute_metrics(
    truth,
    test,
):

    diff = test - truth

    rmse = np.sqrt(
        np.mean(
            diff ** 2
        )
    )

    mae = np.mean(
        np.abs(diff)
    )

    bias = np.mean(
        diff
    )

    corr = np.corrcoef(
        truth.ravel(),
        test.ravel(),
    )[0, 1]

    return {

        "rmse":
            float(rmse),

        "mae":
            float(mae),

        "bias":
            float(bias),

        "corr":
            float(corr),
    }


def pretty_print(
    name,
    metrics,
):

    print()
    print(name)

    for key, value in metrics.items():

        print(
            f"{key}: {value}"
        )
