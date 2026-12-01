import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import ok
from src.config import config

if __name__ == '__main__':
    app = ok.OK(dict(config))
    app.start()
