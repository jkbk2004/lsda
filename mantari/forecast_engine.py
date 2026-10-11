from mantari.common import *

import subprocess
from pathlib import Path


class ForecastEngine:

    def __init__(
        self,
        model_path=None,
    ):

        if model_path is None:
            model_path = MODEL_PATH

        self.model_path = str(
            model_path
        )

    def run_fcst(

        self,

        init_time,

        lead_hours,

        base_dir,

        output_dir,

        members="0",

        batch_size=1,

        no_diffusion=False,

        log_level="INFO",
    ):

        cmd = [

            "python3",

            str(
                SRC_DIR / "fcst.py"
            ),

            self.model_path,

            init_time,

            str(lead_hours),

            "--num_members",
            "1",

            "--members",
            members,

            "--batch_size",
            str(batch_size),

            "--base_dir",
            str(base_dir),

            "--output_dir",
            str(output_dir),

            "--log_level",
            log_level,
        ]

        if no_diffusion:

            cmd.append(
                "--no_diffusion"
            )

        print()
        print(
            "=" * 80
        )
        print(
            "FORECAST ENGINE"
        )
        print(
            "=" * 80
        )

        print(
            " ".join(cmd)
        )

        result = subprocess.run(
            cmd,
            check=True,
        )

        return result.returncode
