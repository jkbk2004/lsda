import numpy as np


class SpatialPCAControlVector:
    """
    Full spatial latent control vector.

    background:
        (1054,65)

    analysis:
        (1054,65)

    increment:
        (1054,65)

    optimizer vector:
        (68510,)
    """

    def __init__(
        self,
        background,
        analysis=None,
    ):

        self.background = np.asarray(
            background,
            dtype=np.float32,
        )

        if analysis is None:

            self.analysis = (
                self.background.copy()
            )

        else:

            self.analysis = np.asarray(
                analysis,
                dtype=np.float32,
            )

        self._validate()

    # =================================================
    # VALIDATION
    # =================================================

    def _validate(self):

        if (
            self.background.shape
            != self.analysis.shape
        ):

            raise ValueError(
                "background and analysis "
                "must have identical shapes"
            )

        if self.background.ndim != 2:

            raise ValueError(
                "expected shape (npoints,nmodes)"
            )

    # =================================================
    # FACTORY
    # =================================================

    @classmethod
    def from_background_coeff_field(
        cls,
        coeff_field,
    ):

        return cls(
            background=coeff_field,
        )

    # =================================================
    # PROPERTIES
    # =================================================

    @property
    def increment(self):

        return (
            self.analysis
            - self.background
        )

    @property
    def shape(self):

        return self.analysis.shape

    @property
    def npoints(self):

        return int(
            self.analysis.shape[0]
        )

    @property
    def nmodes(self):

        return int(
            self.analysis.shape[1]
        )

    @property
    def size(self):

        return int(
            self.analysis.size
        )

    # =================================================
    # VECTORIZATION
    # =================================================

    def flatten(self):

        return self.analysis.ravel()

    def flatten_background(self):

        return self.background.ravel()

    def flatten_increment(self):

        return self.increment.ravel()

    def update_from_vector(
        self,
        vector,
    ):

        vector = np.asarray(
            vector,
            dtype=np.float32,
        )

        self.analysis = vector.reshape(
            self.analysis.shape
        )

    # =================================================
    # METRICS
    # =================================================

    def norm(self):

        return float(
            np.linalg.norm(
                self.increment
            )
        )

    def rms(self):

        return float(
            np.sqrt(
                np.mean(
                    self.increment ** 2
                )
            )
        )

    def max_abs(self):

        return float(
            np.max(
                np.abs(
                    self.increment
                )
            )
        )

    # =================================================
    # RESET
    # =================================================

    def reset(self):

        self.analysis = (
            self.background.copy()
        )

    # =================================================
    # SUMMARY
    # =================================================

    def summary(self):

        print()
        print("=" * 80)
        print("SPATIAL PCA CONTROL VECTOR")
        print("=" * 80)

        print(
            "shape:",
            self.analysis.shape,
        )

        print(
            "npoints:",
            self.npoints,
        )

        print(
            "nmodes:",
            self.nmodes,
        )

        print(
            "size:",
            self.size,
        )

        print(
            "increment norm:",
            self.norm(),
        )

        print(
            "increment rms:",
            self.rms(),
        )

        print(
            "max abs:",
            self.max_abs(),
        )

    # =================================================
    # STRING
    # =================================================

    def __repr__(self):

        return (

            "SpatialPCAControlVector("

            f"shape={self.shape}, "

            f"size={self.size}"

            ")"
        )
