
#!/usr/bin/env python3

import subprocess
import sys

MODULE = "mantari.workflows.test_processor_runtime_v2"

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
