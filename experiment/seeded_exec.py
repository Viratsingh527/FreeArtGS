"""Seed native Python stages without modifying upstream algorithm code."""
import os
from pathlib import Path
import random
import runpy
import sys

import numpy as np
import torch

seed = int(os.environ['FREEARTGS_SEED'])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
script = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[1:]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name='__main__')
