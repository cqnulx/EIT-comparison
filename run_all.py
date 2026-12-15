"""Run all methods using the inputs and results directories beside this script."""

from pathlib import Path

from cpeit.cli import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
