# mantari/rebuild_regression_v2.py

from pathlib import Path

ROOT = Path("mantari")

V2 = ROOT / "regression" / "v2"

WORKFLOWS = ROOT / "workflows"

mapping = {
    "test_processor_runtime_v2.py":
        "test_processor_runtime.py",

    "test_decoder_runtime_v2.py":
        "test_decoder_runtime.py",

    "test_tail_model_runtime_v2.py":
        "test_forecast_mapping.py",

    "test_full_decoder_chain_v2.py":
        "test_processor_response.py",

    "test_full_latent_forecast_runtime_v2.py":
        "test_processor_response.py",

    "test_latent_response_v2.py":
        "test_latent_response.py",
}

template = """
#!/usr/bin/env python3

import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

target = ROOT / "workflows" / "{target}"

print()
print("=" * 80)
print(target.name)
print("=" * 80)

result = subprocess.run(
    [
        sys.executable,
        str(target),
    ]
)

sys.exit(result.returncode)
"""

for outfile, target in mapping.items():

    path = V2 / outfile

    path.write_text(
        template.format(
            target=target
        )
    )

    print(
        "created:",
        path.name,
        "->",
        target,
    )
