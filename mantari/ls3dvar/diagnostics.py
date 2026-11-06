import pandas as pd

import tensorflow as tf

import matplotlib.pyplot as plt


def plot_convergence(
    history,
    output_dir,
    outer_loop,
):
    """
    Plot LS3DVar convergence history.
    """

    if len(history) == 0:
        return

    iters = [
        h["iter"]
        for h in history
    ]

    #
    # --------------------------------------------------
    # Total costs
    # --------------------------------------------------
    #
    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        iters,
        [h["J"] for h in history],
        label="J",
        linewidth=3,
    )

    plt.plot(
        iters,
        [h["Jb"] for h in history],
        label="Jb",
    )

    plt.plot(
        iters,
        [h["Jobs"] for h in history],
        label="Jobs",
    )

    plt.xlabel(
        "Iteration"
    )

    plt.ylabel(
        "Cost"
    )

    plt.title(
        f"LS3DVar Cost Convergence (Outer {outer_loop})"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir
        / f"cost_convergence_outer_{outer_loop:02d}.png",
        dpi=150,
    )

    plt.close()

    #
    # --------------------------------------------------
    # Observation costs
    # --------------------------------------------------
    #
    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        iters,
        [h["JT2M"] for h in history],
        label="JT2M",
    )

    plt.plot(
        iters,
        [h["JD2M"] for h in history],
        label="JD2M",
    )

    plt.plot(
        iters,
        [h["JPS"] for h in history],
        label="JPS",
    )

    plt.yscale(
        "log"
    )

    plt.xlabel(
        "Iteration"
    )

    plt.ylabel(
        "Observation Cost"
    )

    plt.title(
        f"Observation Cost Components (Outer {outer_loop})"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir
        / f"observation_costs_outer_{outer_loop:02d}.png",
        dpi=150,
    )

    plt.close()

    #
    # --------------------------------------------------
    # Gradient / innovation
    # --------------------------------------------------
    #
    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        iters,
        [h["innov_rms"] for h in history],
        label="Innovation RMS",
    )

    plt.plot(
        iters,
        [h["grad_norm"] for h in history],
        label="Gradient Norm",
    )

    plt.yscale(
        "log"
    )

    plt.xlabel(
        "Iteration"
    )

    plt.ylabel(
        "Magnitude"
    )

    plt.title(
        f"Innovation and Gradient (Outer {outer_loop})"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir
        / f"innovation_gradient_outer_{outer_loop:02d}.png",
        dpi=150,
    )

    plt.close()

    #
    # Save raw history
    #
    pd.DataFrame(
        history
    ).to_csv(
        output_dir
        / f"lbfgs_history_outer_{outer_loop:02d}.csv",
        index=False,
    )

def rms(x):

    return float(
        tf.sqrt(
            tf.reduce_mean(
                x ** 2
            )
        )
    )


def summarize_innovations(
    innovation_b,
    innovation_a,
):

    bg_rms = rms(
        innovation_b
    )

    an_rms = rms(
        innovation_a
    )

    bg_mae = float(
        tf.reduce_mean(
            tf.abs(
                innovation_b
            )
        )
    )

    an_mae = float(
        tf.reduce_mean(
            tf.abs(
                innovation_a
            )
        )
    )

    bg_bias = float(
        tf.reduce_mean(
            innovation_b
        )
    )

    an_bias = float(
        tf.reduce_mean(
            innovation_a
        )
    )

    return {

        "background_rms":
            bg_rms,

        "analysis_rms":
            an_rms,

        "background_mae":
            bg_mae,

        "analysis_mae":
            an_mae,

        "background_bias":
            bg_bias,

        "analysis_bias":
            an_bias,

        "improvement_pct":
            100.0
            * (bg_rms - an_rms)
            / bg_rms,
    }
