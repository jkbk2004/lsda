import numpy as np


class PCAControlVector:
    """
    LSDA control vector in PCA coefficient space.

    background
         ↓
    analysis

    increment
         =
    analysis - background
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
    def ndim(self):

        return self.analysis.ndim

    @property
    def shape(self):

        return self.analysis.shape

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
    # UPDATE / RESET
    # =================================================

    def update(
        self,
        analysis,
    ):

        self.analysis = np.asarray(
            analysis,
            dtype=np.float32,
        )

        self._validate()

    def reset(self):

        self.analysis = (
            self.background.copy()
        )

    # =================================================
    # INFO
    # =================================================

    def size(self):

        return int(
            self.analysis.size
        )

    def summary(self):

        print()
        print("=" * 80)
        print("PCA CONTROL VECTOR")
        print("=" * 80)

        print(
            "shape:",
            self.shape,
        )

        print(
            "size:",
            self.size(),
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
            "max abs increment:",
            self.max_abs(),
        )

        print(
            "background mean:",
            float(
                self.background.mean()
            )
        )

        print(
            "analysis mean:",
            float(
                self.analysis.mean()
            )
        )

    # =================================================
    # SAVE
    # =================================================

    def save(
        self,
        filename,
    ):

        np.savez(

            filename,

            background=
                self.background,

            analysis=
                self.analysis,

            increment=
                self.increment,
        )

    # =================================================
    # LOAD
    # =================================================

    @classmethod
    def load(
        cls,
        filename,
    ):

        data = np.load(
            filename
        )

        return cls(

            background=
                data["background"],

            analysis=
                data["analysis"],
        )

    # =================================================
    # STRING
    # =================================================

    def __repr__(self):

        return (
            f"PCAControlVector("
            f"shape={self.shape}, "
            f"norm={self.norm():.6f}"
            f")"
        )
