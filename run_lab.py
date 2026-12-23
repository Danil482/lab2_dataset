"""Run from the root of the repository with the release in data/."""
import argparse
import subprocess
import sys


def execute(*args):
    subprocess.run([sys.executable, *args], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-only", action="store_true",
                        help="Use a course-provided metadata subset without checking media.")
    args = parser.parse_args()
    if not args.text_only:
        execute("-m", "kairos_outreach.check")
    execute("baseline.py")
    execute("solution.py")
    for split in ("val", "test"):
        execute("evaluate.py", "--predictions", "results/predictions/solution.csv", "--split", split)
    execute("report.py")
