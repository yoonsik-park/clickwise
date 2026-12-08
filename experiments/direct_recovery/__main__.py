"""python -m experiments.direct_recovery --model qwen3-vl-8b --out runs/direct_recovery/qwen3-vl-8b [--gpus 0,1]"""

import sys

from ..recovery.driver import main
from . import METHODS, summary

if __name__ == "__main__":
    sys.exit(main("experiments.direct_recovery", METHODS, summary.summarize, "direct_recovery"))
