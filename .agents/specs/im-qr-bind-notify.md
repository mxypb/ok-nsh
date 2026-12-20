# 契约：ok-nsh QQ 官方 Bot 与微信 iLink 扫码一键绑定及推送

## 1. 目标与硬性约束
- **零侵入上游 `ok-script`**：严禁修改 `ok/` 源码与 `requirements.txt`（零新增第三方 pip 依赖；复用已有 `requests`、`cryptography`、`websockets`、`Pillow`、`PySide6`）。
- **凭据零暴露**：扫码拿到的 `app_secret`、`bot_token`、`context_token` 仅写入本地 `configs/QQ 机器人扩展通知.json`（已被 `.gitignore` 忽略），界面与日志均不打印明文密钥。
- **极简界面**：符合极简中文风格，无多余英文副标题或冗长提示。

## 2. 模块一：纯 Python QR 渲染器（`src/notifications/qr_render.py`）
- 零第三方 QR 库依赖：实现标准 ISO/IEC 18004 字节模式 QR 码编码（支持 Version 1–10，纠错等级 L/M，可稳定编码至少 240 字节 UTF-8 URL），输出二维布尔矩阵 `make_qr_matrix(data: str) -> list[list[bool]]` 以及 PNG 字节流 `render_qr_png_bytes(data: str, *, box_size: int = 8, border: int = 4) -> bytes`（复用 `Pillow`）。
- 支持 `decode_data_image_bytes(data_uri: str) -> bytes | None`：当微信 iLink 直接返回 `data:image/...;base64,...` 时安全解码为图片字节（严格校验 MIME 白名单 `image/png`, `image/jpeg`, `image/webp`）。

## 3. 模块二：QQ + 微信扫码绑定与自动认领（`src/notifications/im_qr_bind.py`）
- **核心加解密**：`encrypt_qqbot_secret(plaintext, key_b64, iv=None)` 与 `decrypt_qqbot_secret(encrypted_b64, key_b64)`（基于 `cryptography.hazmat.primitives.ciphers.aead.AESGCM`，AES-256-GCM，12 字节 IV + 密文 + 16 字节 Tag）。
- **统一会话状态模型**：`QrBindState(status, message, qr_png_bytes=None, qr_url="", credentials=None, error="")`，状态枚举：`idle | qr_ready | scanned | waiting_claim | bound | expired | error`。
- **QQ 官方 Bot 扫码与 OpenID 认领（`QQBotQrBinder`）**：
  1. `start(on_update, *, sandbox=False)`：
     - `POST https://q.qq.com/lite/create_bind_task` (`{"key": key_b64}`) 获取 `task_id`；
     - 拼接 `https://q.qq.com/qqbot/openclaw/connect.html?task_id=<task_id>&source=ok-nsh&_wv=2`，调用 `render_qr_png_bytes` 输出二维码并回调 `qr_ready`；
     - 后台轮询 `POST https://q.qq.com/lite/poll_bind_result` (`{"task_id": task_id}`)，`status==1` 回调 `scanned`，`status==3` 回调 `expired`，`status==2` 解密 `bot_encrypt_secret` 拿到 `app_id` + `app_secret` + 可选 `user_openid`。
  2. **自动认领 OpenID**：若 `status==2` 返回了 `user_openid`，直接回调 `bound`；若未返回 `user_openid`（或用户单独调用 `start_claim_openid(app_id, app_secret, on_update, *, sandbox=False)`），回调 `waiting_claim` 并使用 `websockets` 连接 QQ 官方网关（`GET {api_base}/gateway`，鉴权 `op=2` + `intents = 1 << 25` + 心跳 `op=1`），等待用户发来任意私聊 `C2C_MESSAGE_CREATE`（取 `author.user_openid`）或群聊 `@机器人` `GROUP_AT_MESSAGE_CREATE`（取 `group_openid`），收到后被动回复「ok-nsh QQ 通知绑定成功！」并回调 `bound`（带 `target_type` 与 `target_id`），随即断开连接。
- **微信 iLink 扫码与会话认领（`WechatIlinkQrBinder`）**：
  1. `start(on_update, *, base_url="https://ilinkai.weixin.qq.com")`（严格校验 HTTPS 且域名属于 `weixin.qq.com`）：
     - `GET {base_url}/ilink/bot/get_bot_qrcode?bot_type=3` 获取 `qrcode` 与 `qrcode_img_content`（优先 `decode_data_image_bytes`，否则 `render_qr_png_bytes`），回调 `qr_ready`；
     - 后台轮询 `GET {base_url}/ilink/bot/get_qrcode_status?qrcode=...`（带 `iLink-App-ClientVersion: 1`）：`scaned`/`scanned` -> `scanned`，`expired`/`cancelled`/`canceled` -> `expired`，`confirmed` -> 提取 `bot_token`、`baseurl`、`ilink_bot_id`、`ilink_user_id`。
  2. **自动认领会话令牌**：拿到 `bot_token` 后自动回调 `waiting_claim`（或支持用户单独调用 `start_claim_session(bot_token, base_url, on_update)`），长轮询 `POST {base_url}/ilink/bot/getupdates`（带 `build_ilink_headers(bot_token)`），收到用户入站消息（`message_type in (1, None)`）后提取 `from_user_id` 与 `context_token`，回复「ok-nsh 微信通知绑定成功！」并回调 `bound`。
- **安全停止**：所有后台轮询/WebSocket 线程均为 `daemon=True`，响应 `stop()` 与 `exit_event`，并限制最大超时（扫码 300s，认领 180s）。

## 4. 模块三：微信 iLink 推送与测试发送（`src/notifications/options.py`、`qq_notifier.py`）
- `qq_bot_ext_options` 的 `机器人协议` 新增 `微信 iLink (扫码)`（`MODE_WECHAT_ILINK`），新增配置项：
  - `微信 iLink 服务地址` (`"https://ilinkai.weixin.qq.com"`)
  - `微信 iLink Bot Token` (`""`)
  - `微信 iLink 接收用户 ID` (`""`)
  - `微信 iLink 会话令牌` (`""`)
- 新增 `build_ilink_headers(bot_token)` 与 `WechatIlinkSender`（`POST {base_url}/ilink/bot/sendmessage`，校验 `weixin.qq.com` HTTPS 域名，处理 `ret == -14` 过期提示，日志零密钥泄露）。
- 新增 `apply_qq_bind_result(config_dict, creds)`、`apply_wechat_bind_result(config_dict, creds)` 与 `send_test_notification(config_dict, *, http_post=requests.post) -> tuple[bool, str]` 供 UI 页面调用。

## 5. 模块四：AI 故障恢复连通性检测与严格兜底加固（`src/recovery/`）
- 在 `src/recovery/ai_healer.py` 与 `src/recovery/__init__.py` 新增 `test_ai_recovery_connection(config=None, *, http_post=requests.post) -> tuple[bool, str]`：
  - 校验是否已启用、API 地址与模型名称是否填写，按所选协议（自动 / Chat Completions / Responses）发送极简纯文本连通性探测（低 Token、不传图），返回 `(ok, 中文状态与耗时)`；
  - 兼容新模型对 `max_tokens`/`temperature` 的 400 参数限制（400 时自动剥离可选参数重试 1 次）；
  - 日志与返回信息严禁包含明文 API Key。
- 严格兜底保障：
  - `SmartRecoveryManager` 默认关闭 AI，常规运行、人工操作、L1 失焦切回成功时绝不调用 AI；
  - `AiFaultHealer.heal` 在首帧已通过 `verify_resumable(frame)` 复核时直接以 0 步返回且**不计入** `ai_interventions`（仅在实际发起了 AI 介入决策时才计入并通知）。

## 6. 模块五：桌面「通知与自愈」绑定检测页（`src/ui/im_bind_tab.py` + `src/config.py`）
- `ImBindTab(CustomTab)`：`name = "通知与自愈"`，`icon = Icon.NOTIFICATION`（若 `Icon` 无此属性则安全回退 `Icon.APPLICATION`），`add_after_default_tabs = True`。
- 在 `src/config.py` 注册 `config["custom_tabs"] = [["src.ui.im_bind_tab", "ImBindTab"]]`。
- 包含三个极简卡片：
  1. **QQ 机器人通知**：按钮「QQ 扫码绑定」「监听认领 OpenID」「检测 QQ 通知」、二维码预览区、脱敏绑定摘要（仅展示 `AppID` 与目标 ID 末 6 位，绝不展示 `ClientSecret`）与实时生效状态；
  2. **微信扫码通知**：按钮「微信扫码绑定」「刷新微信会话」「检测微信通知」、二维码预览区、脱敏绑定摘要与实时生效状态；
  3. **AI 故障兜底**：脱敏配置摘要（启用状态、协议、模型、已配置 Key 状态，明文不展示）+ 按钮「检测 AI 恢复是否生效」与实时探测结果（明确标注仅在 L1 无法恢复时作为最终兜底启用）。
- 绑定成功后自动写入 `ok.og.app.global_config.get_config(QQ_BOT_EXT_OPTION_NAME)`（通过 `Config.__setitem__` 自动持久化到 `configs/`）并启用扩展通知开关。
- 后台线程通过 Qt Signal 回主线程刷新界面；控件关闭/销毁或 `exit_event` 触发时自动调用所有 binder 的 `stop()`。
