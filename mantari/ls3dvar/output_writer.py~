import numpy as np
import pandas as pd


def save_latents(
    outdir,
    latent_b,
    latent_a,
):

    np.save(
        outdir /
        "latent_background.npy",
        latent_b,
    )

    np.save(
        outdir /
        "latent_analysis.npy",
        latent_a,
    )

    np.save(
        outdir /
        "latent_increment.npy",
        latent_a - latent_b,
    )


def save_lbfgs_history(
    outdir,
    history,
):

    pd.DataFrame(
        history
    ).to_csv(
        outdir /
        "lbfgs_history.csv",
        index=False,
    )


def save_innovation_diagnostics(
    outdir,
    obs_set,
    y_obs,
    background,
    analysis,
):

    pd.DataFrame(
        {
            "station":
                obs_set.stations(),

            "source":
                [
                    obs.source
                    for obs in
                    obs_set.observations
                ],

            "obs":
                y_obs,

            "background":
                background,

            "analysis":
                analysis,

            "innovation_background":
                background - y_obs,

            "innovation_analysis":
                analysis - y_obs,
        }
    ).to_csv(
        outdir /
        "innovation_diagnostics.csv",
        index=False,
    )
