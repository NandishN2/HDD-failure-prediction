import subprocess
import sys

for step in ["load.py", "label.py", "features.py", "train.py", "test.py"]:
    print(f"\n=== {step} ===", flush=True)
    if subprocess.run([sys.executable, step]).returncode != 0:
        sys.exit(f"Stopped: {step} failed")