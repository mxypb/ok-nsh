"""Global ConfigOption definition for ok-nsh extended QQ Bot notifications."""
from __future__ import annotations

from ok import ConfigOption

QQ_BOT_EXT_OPTION_NAME = "QQ 机器人扩展通知"

MODE_ONEBOT = "OneBot v11"
MODE_QQ_OAUTH = "QQ 开放平台 (OAuth2)"
MODE_WEBHOOK = "自定义 Webhook"

ONEBOT_PRIVATE = "私聊"
ONEBOT_GROUP = "群聊"

QQ_TARGET_CHANNEL = "频道"
QQ_TARGET_GROUP = "群聊(OpenID)"
QQ_TARGET_USER = "单聊(OpenID)"

KEY_ENABLED = "启用 QQ 扩展通知"
KEY_MODE = "机器人协议"
KEY_ONEBOT_URL = "OneBot API 地址"
KEY_ONEBOT_TOKEN = "OneBot Access Token"
KEY_ONEBOT_TARGET_TYPE = "OneBot 目标类型"
KEY_ONEBOT_TARGET_ID = "OneBot 目标号码"
KEY_QQ_APP_ID = "QQ Bot AppID"
KEY_QQ_CLIENT_SECRET = "QQ Bot ClientSecret"
KEY_QQ_TARGET_TYPE = "QQ 开放平台目标类型"
KEY_QQ_TARGET_ID = "QQ 开放平台目标 ID"
KEY_QQ_SANDBOX = "使用沙箱环境"
KEY_WEBHOOK_URL = "Webhook 地址"
KEY_WEBHOOK_TOKEN = "Webhook Token"
KEY_ATTACH_SCREENSHOT = "异常中断附带截图"
KEY_IGNORE_MANUAL_STOP = "忽略人工手动停止"

_DEFAULT_CONFIG = {
    KEY_ENABLED: False,
    KEY_MODE: MODE_ONEBOT,
    KEY_ONEBOT_URL: "http://127.0.0.1:3000",
    KEY_ONEBOT_TOKEN: "",
    KEY_ONEBOT_TARGET_TYPE: ONEBOT_PRIVATE,
    KEY_ONEBOT_TARGET_ID: "",
    KEY_QQ_APP_ID: "",
    KEY_QQ_CLIENT_SECRET: "",
    KEY_QQ_TARGET_TYPE: QQ_TARGET_CHANNEL,
    KEY_QQ_TARGET_ID: "",
    KEY_QQ_SANDBOX: False,
    KEY_WEBHOOK_URL: "",
    KEY_WEBHOOK_TOKEN: "",
    KEY_ATTACH_SCREENSHOT: True,
    KEY_IGNORE_MANUAL_STOP: True,
}

_CONFIG_TYPE = {
    KEY_ENABLED: {
        "sub_configs": {
            True: [
                KEY_MODE,
                KEY_ATTACH_SCREENSHOT,
                KEY_IGNORE_MANUAL_STOP,
            ],
        },
    },
    KEY_MODE: {
        "type": "drop_down",
        "options": [MODE_ONEBOT, MODE_QQ_OAUTH, MODE_WEBHOOK],
        "sub_configs": {
            MODE_ONEBOT: [
                KEY_ONEBOT_URL,
                KEY_ONEBOT_TOKEN,
                KEY_ONEBOT_TARGET_TYPE,
                KEY_ONEBOT_TARGET_ID,
            ],
            MODE_QQ_OAUTH: [
                KEY_QQ_APP_ID,
                KEY_QQ_CLIENT_SECRET,
                KEY_QQ_TARGET_TYPE,
                KEY_QQ_TARGET_ID,
                KEY_QQ_SANDBOX,
            ],
            MODE_WEBHOOK: [
                KEY_WEBHOOK_URL,
                KEY_WEBHOOK_TOKEN,
            ],
        },
    },
    KEY_ONEBOT_URL: {"type": "line_edit", "minimum_width": 420, "maximum_width": 640},
    KEY_ONEBOT_TOKEN: {"type": "line_edit"},
    KEY_ONEBOT_TARGET_TYPE: {"type": "drop_down", "options": [ONEBOT_PRIVATE, ONEBOT_GROUP]},
    KEY_ONEBOT_TARGET_ID: {"type": "line_edit"},
    KEY_QQ_APP_ID: {"type": "line_edit"},
    KEY_QQ_CLIENT_SECRET: {"type": "line_edit"},
    KEY_QQ_TARGET_TYPE: {
        "type": "drop_down",
        "options": [QQ_TARGET_CHANNEL, QQ_TARGET_GROUP, QQ_TARGET_USER],
    },
    KEY_QQ_TARGET_ID: {"type": "line_edit"},
    KEY_WEBHOOK_URL: {"type": "line_edit", "minimum_width": 420, "maximum_width": 640},
    KEY_WEBHOOK_TOKEN: {"type": "line_edit"},
}

_CONFIG_DESCRIPTION = {
    KEY_ENABLED: "开启后在任务完成、异常中断或 AI 自愈时推送 QQ 通知（与 ok-script 原生通知并存）",
    KEY_MODE: "选择 QQ 机器人协议：OneBot v11（NapCat/LLOneBot/Lagrange）、QQ 开放平台 OAuth2 或自定义 Webhook",
    KEY_ONEBOT_URL: "OneBot v11 HTTP 服务地址，例如 http://127.0.0.1:3000",
    KEY_ONEBOT_TOKEN: "可选，OneBot HTTP Access Token（仅保存于本地 configs/，不会上传）",
    KEY_ONEBOT_TARGET_TYPE: "发送到好友私聊或 QQ 群",
    KEY_ONEBOT_TARGET_ID: "目标 QQ 号（私聊）或 QQ 群号（群聊）",
    KEY_QQ_APP_ID: "QQ 开放平台机器人的 AppID",
    KEY_QQ_CLIENT_SECRET: "QQ 开放平台机器人的 AppSecret / ClientSecret（仅保存于本地 configs/）",
    KEY_QQ_TARGET_TYPE: "发送目标类型：频道子频道 ID、群聊 OpenID 或单聊 OpenID",
    KEY_QQ_TARGET_ID: "对应的 channel_id / group_openid / openid",
    KEY_QQ_SANDBOX: "测试阶段使用 sandbox.api.sgroup.qq.com",
    KEY_WEBHOOK_URL: "接收 JSON 通知的自定义 Webhook 地址",
    KEY_WEBHOOK_TOKEN: "可选，以 Authorization: Bearer 发送的鉴权令牌",
    KEY_ATTACH_SCREENSHOT: "异常中断时附带当前游戏画面截图（OneBot v11 与 Webhook 直接发图）",
    KEY_IGNORE_MANUAL_STOP: "手动点击停止/暂停时不发送远程 QQ 通知，避免打扰",
}

qq_bot_ext_options = ConfigOption(
    QQ_BOT_EXT_OPTION_NAME,
    dict(_DEFAULT_CONFIG),
    description="支持 OneBot v11（私聊/群/发图）与新版 QQ 开放平台 OAuth2 机器人通知",
    config_description=dict(_CONFIG_DESCRIPTION),
    config_type=dict(_CONFIG_TYPE),
)
