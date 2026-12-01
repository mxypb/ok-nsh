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
    debug_config = dict(config)
    debug_config['debug'] = True
    app = ok.OK(debug_config)
    app.start()
