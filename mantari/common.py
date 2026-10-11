from pathlib import Path

# =====================================================
# REPOSITORY
# =====================================================

REPO_ROOT = Path(__file__).resolve().parent.parent

# =====================================================
# CONFIGURATION
# =====================================================

CONFIG_DIR = (
    REPO_ROOT
    / "mantari"
    / "config"
)

TEST_CONFIG = (
    CONFIG_DIR
    / "test.yaml"
)

DEFAULT_CONFIG = (
    CONFIG_DIR
    / "default.yaml"
)

# =====================================================
# SOURCE
# =====================================================

SRC_DIR = REPO_ROOT / "src"

MODEL_PATH = (
    REPO_ROOT
    / "net-diffusion"
    / "model.keras"
)

# =====================================================
# EXPERIMENT ROOT
# =====================================================

EXPERIMENTS_DIR = (
    REPO_ROOT
    / "experiments"
)

# =====================================================
# DATA DIRECTORIES
# =====================================================

LATENT_DIR = (
    EXPERIMENTS_DIR
    / "latent"
)

DECODER_DIR = (
    EXPERIMENTS_DIR
    / "decoder_state"
)

LATENT_MODES_DIR = (
    EXPERIMENTS_DIR
    / "latent_modes"
)

FIGURE_DIR = (
    EXPERIMENTS_DIR
    / "figures"
)

REF_INPUT_DIR = (
    EXPERIMENTS_DIR
    / "reference_inputs"
)

SCRATCH_DIR = (
    EXPERIMENTS_DIR
    / "scratch"
)

LSDA_DIR = (
    EXPERIMENTS_DIR
    / "lsda"
)

ARCHIVE_DIR = (
    EXPERIMENTS_DIR
    / "archive"
)

# =====================================================
# INPUT STATE
# =====================================================

HRRRCAST_MODEL_INPUT = (
    REF_INPUT_DIR
    / "hrrrcast_model_input.npy"
)

# =====================================================
# LATENT FILES
# =====================================================

LATENT_BACKGROUND = (
    LATENT_DIR
    / "latent_background.npy"
)

LATENT_PERTURBED = (
    LATENT_DIR
    / "latent_perturbed.npy"
)

LATENT_STD = (
    LATENT_DIR
    / "latent_channel_std.npy"
)

LATENT_COEFF = (
    LATENT_DIR
    / "latent_coefficients.npy"
)

LATENT_MEAN = (
    LATENT_DIR
    / "latent_mean.npy"
)

LATENT_PCA_BASIS = (
    LATENT_DIR
    / "latent_pca_basis.npy"
)

LATENT_PCA_VAR = (
    LATENT_DIR
    / "latent_pca_variance.npy"
)

LATENT_PCA_CUM = (
    LATENT_DIR
    / "latent_pca_cumulative.npy"
)

LATENT_RECON_020 = (
    LATENT_DIR
    / "latent_recon_020.npy"
)

LATENT_RECON_035 = (
    LATENT_DIR
    / "latent_recon_035.npy"
)

LATENT_RECON_065 = (
    LATENT_DIR
    / "latent_recon_065.npy"
)

# =====================================================
# DECODER STATE FILES
# =====================================================

PROCESSED_INPUTS = (
    DECODER_DIR
    / "processed_inputs.npy"
)

ENCODER0_MAXPOOL = (
    DECODER_DIR
    / "encoder0_maxpool.npy"
)

ENCODER1_MAXPOOL = (
    DECODER_DIR
    / "encoder1_maxpool.npy"
)

TIME_EMBEDDING = (
    DECODER_DIR
    / "time_embedding.npy"
)

PROCESSOR_OUTPUT = (
    DECODER_DIR
    / "processor_output.npy"
)

FORECAST_REFERENCE = (
    DECODER_DIR
    / "forecast_reference.npy"
)

DECODER_OUTPUT = (
    DECODER_DIR
    / "decoder_output.npy"
)

DECODER_FORECAST = (
    DECODER_DIR
    / "decoder_forecast.npy"
)

# =====================================================
# LSDA PRODUCTS
# =====================================================

LSDA_ANALYSIS = (
    LSDA_DIR
    / "latent_analysis.npy"
)

LSDA_COEFFICIENTS = (
    LSDA_DIR
    / "analysis_coefficients.npy"
)

LSDA_COST_HISTORY = (
    LSDA_DIR
    / "cost_history.npy"
)

# =====================================================
# HELPERS
# =====================================================

def latent_plus_file(mode: int):

    return (
        LATENT_MODES_DIR
        / f"latent_pc{mode:02d}_plus.npy"
    )


def latent_minus_file(mode: int):

    return (
        LATENT_MODES_DIR
        / f"latent_pc{mode:02d}_minus.npy"
    )


def experiment_file(
    subdir: str,
    filename: str,
):

    return (
        EXPERIMENTS_DIR
        / subdir
        / filename
    )


def ensure_dirs():
    """
    Create all experiment directories.
    Safe to call from any workflow.
    """

    for d in [
        LATENT_DIR,
        DECODER_DIR,
        LATENT_MODES_DIR,
        FIGURE_DIR,
        REF_INPUT_DIR,
        SCRATCH_DIR,
        LSDA_DIR,
        ARCHIVE_DIR,
    ]:
        d.mkdir(
            parents=True,
            exist_ok=True,
        )
