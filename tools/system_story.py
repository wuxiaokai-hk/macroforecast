"""
The process story of a system run (several related targets forecast together): an HTML page and a PowerPoint deck.

    python tools/system_story.py --config config/system_example.yaml
    python tools/system_story.py --config config/system_example.yaml --theme midnight

Reads outputs/<run_name>/system/ and writes outputs/<run_name>/system/story/system_story.html and .pptx. Each
target's own story: python tools/process_story.py --config outputs/<run>/targets/<name>/run_config.yaml.
"""
import argparse
import os
import sys
import warnings

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from src.reporting import system_story  # noqa: E402
from src.reporting import themes as TH  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config", "system_example.yaml"))
    ap.add_argument("--run-dir", default=None, help="the run's folder (default outputs/<run_name>)")
    ap.add_argument("--format", default="both", choices=["html", "pptx", "both"])
    ap.add_argument("--theme", default=None, help="look of the deck and page: " + ", ".join(TH.THEMES))
    a = ap.parse_args()
    system_story.make(a.config, a.run_dir, a.format, a.theme)


if __name__ == "__main__":
    main()
