import xarray as xr
import numpy as np

OP_DIR = (
    "/home/jonggyunkim/runs/s3/"
    "HRRRCast-live/subrun.ref/"
    "20260811/00"
)

ST_DIR = (
    "/home/jonggyunkim/runs/s3/"
    "wxbox_cylc/external/"
    "HRRRCast-live/experiments/20260811/00"
)

LEADS = [1, 2, 3]

FIELDS = [

    "T2M",
    "D2M",
]


def run():

    for lead in LEADS:

        ds_op = xr.open_dataset(
            f"{OP_DIR}/hrrrcast_m00_f{lead:02d}.nc"
        )

        ds_st = xr.open_dataset(
            f"{ST_DIR}/hrrrcast_m00_f{lead:02d}.nc"
        )

        for field in FIELDS:

            truth = np.asarray(
                ds_op[field]
            ).ravel()

            test = np.asarray(
                ds_st[field]
            ).ravel()

            corr = np.corrcoef(
                truth,
                test,
            )[0, 1]

            assert corr > 0.98, (
                f"{field} f{lead:02d}: corr={corr}"
            )

        ds_op.close()
        ds_st.close()

    print(
        "PASS forecast reproduction"
    )


if __name__ == "__main__":
    run()
