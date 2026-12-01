"""无头 MCP 开发调试入口，用于 AI 代理实时截图、调测任务与排查识别。"""
import argparse
import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import ok
from src.config import config


def main():
    parser = argparse.ArgumentParser(description='Start ok-nsh in headless MCP mode')
    parser.add_argument('--port', type=int, default=8765, help='MCP server port (default: 8765)')
    args = parser.parse_args()

    mcp_config = copy.deepcopy(config)
    mcp_config['debug'] = True
    mcp_config['gui'] = None
    mcp_config['mcp'] = {
        'enabled': True,
        'port': args.port,
        'artifact_directory': str(ROOT / 'logs' / 'mcp'),
    }
    app = ok.OK(mcp_config)
    app.start()


if __name__ == '__main__':
    main()
