import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import ok
import pyappify
from ok.util.GlobalConfig import CREATE_DESKTOP_SHORTCUT, CREATE_START_MENU_SHORTCUT, basic_options
from src.config import config


def configure_shortcuts(app):
    """Keep NSIS shortcuts pointing at the installed EXE for either setup variant."""
    path = getattr(pyappify, "app_json_path", None)
    http_setup = path and Path(path).with_name("pyappify-http-setup.json").is_file()
    if getattr(pyappify, "pyappify_executable", None) or http_setup:
        options = app.global_config.get_config(basic_options)
        registered = app.global_config.config_options[basic_options.name]
        keys = (CREATE_DESKTOP_SHORTCUT, CREATE_START_MENU_SHORTCUT) if http_setup else (CREATE_DESKTOP_SHORTCUT,)
        for key in keys:
            options[key] = False
            registered.config_type[key] = {'hidden': True}


if __name__ == '__main__':
    if callable(getattr(pyappify, "is_package_install", None)) and pyappify.is_package_install():
        try:
            pyappify.install_portable_launcher()
        except (OSError, RuntimeError, ValueError) as error:
            logging.warning("Could not add the portable launcher. The CMD still works. %s", error)
    app = ok.OK(dict(config))
    configure_shortcuts(app)
    app.start()
