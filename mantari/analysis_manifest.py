from pathlib import Path
from datetime import datetime
import yaml


class AnalysisManifest:

    def __init__(
        self,
        case_name,
        source_npz,
        metadata=None,
    ):

        self.case_name = case_name
        self.source_npz = source_npz

        self.metadata = metadata or {}

    def to_dict(self):

        return {

            "case_name":
                self.case_name,

            "source_npz":
                str(self.source_npz),

            "created_utc":
                datetime.utcnow().isoformat(),

            **self.metadata,
        }

    def save(
        self,
        filename,
    ):

        filename = Path(filename)

        with open(
            filename,
            "w",
        ) as f:

            yaml.safe_dump(
                self.to_dict(),
                f,
                sort_keys=False,
            )

        return filename
