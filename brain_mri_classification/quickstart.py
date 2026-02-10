#!/usr/bin/env python3
import sys
import subprocess
from pathlib import Path

def run_command(command, description):
    print(f"\n{'='*70}")
    print(f"⏳ {description}")
    print(f"{'='*70}")
    try:
        result = subprocess.run(command, shell=True, check=True)
        print(f"✓ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        return False

def main():
    print("\n" + "="*70)
    print("BRAIN MRI CLASSIFICATION - QUICK START".center(70))
    print("="*70)
    
    project_root = Path(__file__).parent
    
    print(f"\nProject root: {project_root}")
    print(f"Python version: {sys.version}")
    
    req_file = project_root / "requirements.txt"
    if not run_command(
        f"pip install -r {req_file}",
        "Installing dependencies"
    ):
        return 1
    
    main_file = project_root / "main.py"
    if not run_command(
        f"python {main_file}",
        "Running main pipeline"
    ):
        return 1
    
    print(f"\n{'='*70}")
    print("✓ PROJECT COMPLETED SUCCESSFULLY!".center(70))
    print(f"{'='*70}")
    print(f"\nCheck outputs in: {project_root}/outputs/")
    print(f"  - Plots: outputs/plots/")
    print(f"  - Grad-CAM: outputs/grad_cam/")
    print(f"  - Models: outputs/models/")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
