
#!/usr/bin/env python3

import subprocess
import sys

MODULE = "mantari.workflows.test_full_latent_forecast_runtime"

print()
print("=" * 80)
print(MODULE)
print("=" * 80)

result = subprocess.run(
    [
        sys.executable,
        "-m",
        MODULE,
    ]
)

sys.exit(
    result.returncode
)
