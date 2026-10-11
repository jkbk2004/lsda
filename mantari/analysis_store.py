from pathlib import Path
import numpy as np

from mantari.analysis_manifest import (
    AnalysisManifest,
)


class AnalysisStore:

    def __init__(
        self,
        root,
    ):

        self.root = Path(root)

        self.root.mkdir(
            parents=True,
            exist_ok=True,
        )

    def save_analysis(

        self,

        analysis,

        case_name,

        source_npz,
    ):

        np.save(

            self.root
            / "latent_analysis.npy",

            analysis.latent_analysis,
        )

        np.save(

            self.root
            / "analysis_coefficients.npy",

            analysis.coefficients,
        )

        if (
            analysis.cost_history
            is not None
        ):

            np.save(

                self.root
                / "cost_history.npy",

                analysis.cost_history,
            )

        if (
            analysis.grad_history
            is not None
        ):

            np.save(

                self.root
                / "grad_history.npy",

                analysis.grad_history,
            )

        manifest = AnalysisManifest(

            case_name=
                case_name,

            source_npz=
                source_npz,
        )

        manifest.save(

            self.root
            / "analysis_manifest.yaml"
        )

        return self.root
