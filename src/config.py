import os
from pathlib import Path

from src.notifications import qq_bot_ext_options
from src.recovery import ai_recovery_options

version = "v0.1.0"
# 不需要手动修改 version，GitHub Actions 按 tag 打包时会自动更新


def _find_launcher_near(path_text: str | None) -> str | None:
    if not path_text:
        return None
    candidate = Path(path_text.strip().strip('"'))
    base = candidate.parent if candidate.suffix.casefold() == ".exe" else candidate
    for folder in (base, *base.parents[:4]):
        launcher = folder / "Launcher.exe"
        if launcher.is_file():
            return str(launcher)
    return None


def calculate_pc_exe_path(running_path=None):
    """定位逆水寒手游桌面版启动器（Launcher.exe），方便未启动游戏时一键拉起。"""
    if found := _find_launcher_near(running_path):
        return found

    default_candidates = (
        Path(r"C:\Program Files\逆水寒手游\Launcher.exe"),
        Path(r"D:\逆水寒手游\Launcher.exe"),
    )
    for candidate in default_candidates:
        if candidate.is_file():
            return str(candidate)

    try:
        import winreg
    except ImportError:
        return None

    uninstall_key = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(root, uninstall_key, 0, winreg.KEY_READ | view) as key:
                    for index in range(winreg.QueryInfoKey(key)[0]):
                        try:
                            subkey_name = winreg.EnumKey(key, index)
                            with winreg.OpenKey(key, subkey_name) as subkey:
                                try:
                                    display_name = str(winreg.QueryValueEx(subkey, "DisplayName")[0])
                                except OSError:
                                    display_name = ""
                                text = f"{subkey_name} {display_name}".casefold()
                                if "逆水寒" not in text and "nshm" not in text:
                                    continue
                                for value_name in ("InstallPath", "InstallLocation", "DisplayIcon", "UninstallString"):
                                    try:
                                        reg_path = str(winreg.QueryValueEx(subkey, value_name)[0])
                                    except OSError:
                                        continue
                                    if found := _find_launcher_near(reg_path):
                                        return found
                        except OSError:
                            continue
            except OSError:
                continue
    return None


gui_config = {
    'type': 'qt',
    'window_size': {
        'width': 1200,
        'height': 800,
        'min_width': 900,
        'min_height': 600,
    },
}

config = {
    'custom_tasks': True,
    'debug': False,
    'gui': gui_config,
    'config_folder': 'configs',
    'screenshots_folder': 'screenshots',
    'gui_icon': 'icons/icon.png',
    'gui_title': 'ok-nsh',
    'game_name': '逆水寒手游',
    'log_file': 'logs/ok-nsh.log',
    'error_log_file': 'logs/ok-nsh_error.log',
    'wait_until_before_delay': 0,
    'wait_until_check_delay': 0,
    'wait_until_settle_time': 0,
    'start_timeout': 120,
    'ocr': {
        'lib': 'onnxocr',
        'auto_simplify': True,
        'params': {
            'use_openvino': True,
        },
    },
    'windows': {
        'exe': ['nshm.exe'],
        'calculate_pc_exe_path': calculate_pc_exe_path,
        'interaction': ['Pynput', 'PyDirect', 'ForegroundPostMessage', 'PostMessage'],
        'capture_method': ['BitBlt_RenderFull', 'WGC', 'BitBlt'],
        'check_hdr': False,
        'force_no_hdr': False,
        'require_bg': True,
    },
    'supported_resolution': {
        'ratio': '16:9',
        'min_size': (1280, 720),
        'resize_to': [(2560, 1440), (1920, 1080), (1600, 900), (1280, 720)],
    },
    'template_matching': {
        'template_folder': os.path.join('assets', 'templates'),
        'default_horizontal_variance': 0.002,
        'default_vertical_variance': 0.002,
        'default_threshold': 0.8,
    },
    'links': {
        'default': {
            'github': 'https://github.com/mxypb/ok-nsh',
            'faq': 'https://github.com/mxypb/ok-nsh/releases',
        },
    },
    'about': """
    <p><strong>ok-nsh</strong> 是基于 ok-script 框架构建的《逆水寒手游》桌面版专用自动化程序。</p>
    <p>内置任务：千蛊迷阵自动刷副本、青崖书自动每日任务、八荒会战自动攻击辎重车、自动激情战场、世界频道自动发言。</p>
    <p style="color:#c93b2b;"><strong>提示：</strong>本工具仅供个人学习与自动化研究使用，请在了解相关风险后再使用。</p>
    """,
    'version': version,
    'my_app': ['src.globals', 'Globals'],
    'custom_tabs': [
        ['src.ui.im_bind_tab', 'ImBindTab'],
    ],
    'global_configs': [
        qq_bot_ext_options,
        ai_recovery_options,
    ],
    'onetime_tasks': [
        ['src.automation.task_adapter', 'NshmFarmTask'],
        ['src.automation.daily_task', 'NshmDailyTask'],
        ['src.automation.cart_task', 'NshmCartTask'],
        ['src.automation.battlefield_task', 'NshmBattlefieldTask'],
        ['src.world_chat.world_chat_task', 'WorldChatTask'],
        ['ok', 'DiagnosisTask'],
    ],
    'trigger_tasks': [],
}
