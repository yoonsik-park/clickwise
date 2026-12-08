"""python -m experiments.recovery --model qwen3-vl-8b --out runs/recovery/qwen3-vl-8b [--gpus 0,1]"""

import sys

from . import METHODS, summary
from .driver import main

if __name__ == "__main__":
    sys.exit(main("experiments.recovery", METHODS, summary.summarize, "recovery"))
