"""Global ConfigOption definition for ok-nsh layered fault recovery (L0/L1/L2 AI)."""
from __future__ import annotations

from typing import Any

from ok import ConfigOption

AI_RECOVERY_OPTION_NAME = "智能故障恢复"

PROTOCOL_AUTO = "自动识别"
PROTOCOL_CHAT_COMPLETIONS = "OpenAI Chat Completions"
PROTOCOL_RESPONSES = "OpenAI Responses"

KEY_AUTO_REFOCUS = "启用非人工失焦自动切回"
KEY_HUMAN_WINDOW_SEC = "人工操作判定窗口（秒）"
KEY_HUMAN_IDLE_RESUME_SEC = "人工切窗空闲自动切回（秒）"
KEY_AI_ENABLED = "启用 AI 视觉故障接管"
KEY_AI_PROTOCOL = "AI 接口协议"
KEY_AI_API_URL = "AI API 地址"
KEY_AI_API_KEY = "AI API Key"
KEY_AI_MODEL = "AI 模型名称"
KEY_AI_MAX_STEPS = "单次故障最大 AI 步数"
KEY_AI_MAX_INTERVENTIONS = "单次任务最大 AI 介入次数"
KEY_AI_TIMEOUT_SEC = "AI 单次请求超时（秒）"

AI_RECOVERY_SECRET_KEYS: tuple[str, ...] = (KEY_AI_API_KEY,)

DEFAULT_AI_RECOVERY_CONFIG: dict[str, Any] = {
    KEY_AUTO_REFOCUS: True,
    KEY_HUMAN_WINDOW_SEC: 3.0,
    KEY_HUMAN_IDLE_RESUME_SEC: 15.0,
    KEY_AI_ENABLED: False,
    KEY_AI_PROTOCOL: PROTOCOL_AUTO,
    KEY_AI_API_URL: "",
    KEY_AI_API_KEY: "",
    KEY_AI_MODEL: "",
    KEY_AI_MAX_STEPS: 5,
    KEY_AI_MAX_INTERVENTIONS: 3,
    KEY_AI_TIMEOUT_SEC: 20.0,
}

_MANAGED_GROUP = "_ok_nsh_managed"

_CONFIG_TYPE: dict[str, Any] = {
    KEY_AUTO_REFOCUS: {"group": _MANAGED_GROUP, "hidden": True},
    KEY_HUMAN_WINDOW_SEC: {"group": _MANAGED_GROUP, "hidden": True},
    KEY_HUMAN_IDLE_RESUME_SEC: {"group": _MANAGED_GROUP, "hidden": True},
    KEY_AI_ENABLED: {"group": _MANAGED_GROUP, "hidden": True},
    KEY_AI_PROTOCOL: {
        "group": _MANAGED_GROUP,
        "hidden": True,
        "type": "drop_down",
        "options": [
            PROTOCOL_AUTO,
            PROTOCOL_CHAT_COMPLETIONS,
            PROTOCOL_RESPONSES,
        ],
    },
    KEY_AI_API_URL: {"group": _MANAGED_GROUP, "hidden": True, "type": "line_edit"},
    KEY_AI_API_KEY: {"group": _MANAGED_GROUP, "hidden": True, "type": "line_edit"},
    KEY_AI_MODEL: {"group": _MANAGED_GROUP, "hidden": True, "type": "line_edit"},
    KEY_AI_MAX_STEPS: {"group": _MANAGED_GROUP, "hidden": True},
    KEY_AI_MAX_INTERVENTIONS: {"group": _MANAGED_GROUP, "hidden": True},
    KEY_AI_TIMEOUT_SEC: {"group": _MANAGED_GROUP, "hidden": True},
}

_CONFIG_DESCRIPTION: dict[str, str] = {
    KEY_AUTO_REFOCUS: "非人工原因导致游戏失焦时自动切回游戏窗口；若判定为人工主动切窗则先让出焦点",
    KEY_HUMAN_WINDOW_SEC: "游戏失焦时，若距上次真实物理键鼠操作不超过此秒数，判定为人工主动切窗",
    KEY_HUMAN_IDLE_RESUME_SEC: "人工主动切窗后不强行抢焦，等待连续无键鼠操作满此秒数后再自动切回游戏（0 表示一直等到手动切回或任务停止）",
    KEY_AI_ENABLED: "默认关闭；开启后仅在 L1 失焦恢复耗尽或未知弹窗/画面阻塞时启用视觉模型协助恢复（AI API Key 已采用本机加密存储，请在「通知与自愈」页密码框录入）",
    KEY_AI_PROTOCOL: "选择多模态模型接口协议：自动识别、OpenAI Chat Completions 或 OpenAI Responses",
    KEY_AI_API_URL: "支持接口基地址（自动补全 /chat/completions 或 /responses）或完整端点 URL",
    KEY_AI_API_KEY: "视觉模型 API Key（已采用本机加密存储，请在「通知与自愈」页密码框录入，不会上传或写入日志）",
    KEY_AI_MODEL: "支持图像输入的模型名称，例如 gpt-4o / gpt-4.1 / qwen-vl-max",
    KEY_AI_MAX_STEPS: "单次故障 AI 最多执行的恢复动作步数，超限自动停止",
    KEY_AI_MAX_INTERVENTIONS: "单次任务运行期间最多允许 AI 介入的次数，超限自动停止",
    KEY_AI_TIMEOUT_SEC: "单次 AI HTTP 请求超时上限（秒）",
}

ai_recovery_options = ConfigOption(
    AI_RECOVERY_OPTION_NAME,
    dict(DEFAULT_AI_RECOVERY_CONFIG),
    description="非人工失焦自动切回、人工切窗空闲恢复，以及可选的多模态 AI 安全故障接管",
    config_description=dict(_CONFIG_DESCRIPTION),
    config_type=dict(_CONFIG_TYPE),
)


def get_ai_recovery_config() -> dict[str, Any] | None:
    """Read current smart fault recovery config from ok.og.app.global_config if available."""
    try:
        from ok import og

        app = getattr(og, "app", None)
        gc = getattr(app, "global_config", None)
        if gc is None:
            return None
        cfg = gc.get_config(AI_RECOVERY_OPTION_NAME)
        return dict(cfg) if isinstance(cfg, dict) else None
    except Exception:
        return None
