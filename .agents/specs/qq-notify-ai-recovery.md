# 契约：ok-nsh QQ Bot 扩展通知 + 非人工故障分层自愈（L0/L1/L2 AI）

## 1. 目标与硬性约束
- **零侵入上游 `ok-script`**：严禁修改 `.venv/Lib/site-packages/ok/` 源码，严禁 Monkey-Patch `ok` 私有方法，严禁修改 `requirements.txt` 引入上游之外的第三方包（仅复用标准库 + `requests` + `cv2` + `numpy` + `PIL` + `pywin32`/`ctypes`）。
- **配置与凭据安全**：全部新增设置通过 `ok.ConfigOption` 注册到 `src/config.py` 的 `config["global_configs"]`（自动持久化到被 `.gitignore` 忽略的 `configs/`）；日志严禁打印任何 Token / ClientSecret / API Key。
- **保留全部既有行为与测试**：现有 162 项离线测试必须持续全绿，不破坏任何既有公开签名。

## 2. 模块一：QQ Bot 扩展通知（`src/notifications/` + `src/globals.py`）
- **配置项**：`QQ_BOT_EXT_OPTION_NAME = "QQ 机器人扩展通知"`（`qq_bot_ext_options`）：
  - `启用 QQ 扩展通知` (`False`)
  - `机器人协议`：`OneBot v11` / `QQ 开放平台 (OAuth2)` / `自定义 Webhook`
  - OneBot v11：HTTP 地址、Access Token、目标类型（`私聊`/`群聊`）、目标号码（支持发送文本 + JPEG Base64 截图消息段）
  - QQ 开放平台 (OAuth2)：`AppID`、`ClientSecret`（自动调 `bots.qq.com/app/getAppAccessToken` 缓存并过期前刷新）、目标类型（`频道`/`群聊(OpenID)`/`单聊(OpenID)`）、目标 ID、沙箱开关
  - 自定义 Webhook：URL + Bearer Token（发送 JSON 含 `images_base64`）
  - 通用开关：`异常中断附带截图` (`True`)、`忽略人工手动停止` (`True`)
- **事件桥接**：`src/globals.py` 的 `Globals(exit_event)` 创建 `QQExtNotificationBridge` 并订阅 `ok.core.events.communicate.notification`，在 `exit_event` 触发时清理断开；与 `ok-script` 原生 `NotificationManager` 完全并存。
- **统一汇报器**：`notify_task_event(task, *, status, detail, title=None, progress=None, frame=None, error=False, manual_stop=False, tray=True)`，覆盖全部 4 个任务（`NshmFarmTask`、`NshmDailyTask`、`NshmCartTask`、`WorldChatTask`）。

## 3. 模块二：非人工故障分层自愈（`src/recovery/`）
- **配置项**：`AI_RECOVERY_OPTION_NAME = "智能故障恢复"`（`ai_recovery_options`）：
  - `启用非人工失焦自动切回` (`True`)
  - `人工操作判定窗口（秒）` (`3.0`)：失焦时若 `GetLastInputInfo` 显示距上次真实键鼠输入 <= 此值，判定为人工主动切窗
  - `人工切窗空闲自动切回（秒）` (`15.0`)：判定为人工主动切窗后不强行抢焦，等待用户连续无键鼠操作满此秒数后再自动切回游戏续跑（设为 `0` 表示一直等到任务超时/手动切回）；等待期间用户点停止/暂停/热键立即终止
  - `启用 AI 视觉故障接管` (`False`)
  - `AI 接口协议`：`自动识别` / `OpenAI Chat Completions` / `OpenAI Responses`
  - `AI API 地址` (`""`)：支持基地址（自动补 `/chat/completions` 或 `/responses`）或完整端点 URL
  - `AI API Key` (`""`)
  - `AI 模型名称` (`""`)
  - `单次故障最大 AI 步数` (`5`)
  - `单次任务最大 AI 介入次数` (`3`)
  - `AI 单次请求超时（秒）` (`20.0`)
- **精确公开接口（供 `author-integrate` 调用）**：
  - `src/recovery/__init__.py` 导出：
    - `AI_RECOVERY_OPTION_NAME`, `ai_recovery_options`, `get_ai_recovery_config`
    - `InterruptionKind` (`MANUAL_STOP`, `MANUAL_FOCUS_SWITCH`, `SYSTEM_FOCUS_LOSS`, `GAME_OBSTRUCTION`)
    - `FocusGuard`：`record_automation_input()`, `idle_seconds()`, `is_recent_human_input(window_sec)`, `wait_for_human_idle(idle_target_sec, check_cancelled, wait_fn, is_game_focused=None) -> bool`, `classify_interruption(is_manual_stop, is_focused, recent_human_window)`
    - `AiAction`, `AiRecoveryResult`, `AiFaultHealer`：`heal(task_name, expected_state, capture_frame, execute_click, execute_key, refocus_game, verify_resumable, check_cancelled, recent_events=None, run_dir=None) -> AiRecoveryResult`
    - `RecoveryOutcome`, `SmartRecoveryManager`：`recover_focus(...) -> RecoveryOutcome`, `recover_obstruction(...) -> RecoveryOutcome`
- **双协议 AI 请求与解析**：
  - **OpenAI Chat Completions**（`/chat/completions`）：`messages` 中使用 `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`，提取 `choices[0].message.content`。
  - **OpenAI Responses**（`/responses`）：`input` 中使用 `{"type": "input_text", "text": ...}` + `{"type": "input_image", "image_url": "data:image/jpeg;base64,..."}`，优先提取顶层 `output_text`，回退拼接 `output[].content[]` 中的 `output_text`/`text`。
  - **自动识别**：URL 以 `/responses` 结尾走 Responses，以 `/chat/completions` 结尾走 Chat Completions，否则默认 Chat Completions（补全 `/chat/completions`；若显式选择 Responses 则补全 `/responses`）。
- **硬安全护栏**：
  - JSON 动作白名单：`click`（归一化坐标校验 `0.02 <= x <= 0.98`, `0.02 <= y <= 0.98`）、`press_key`（仅允许 `esc`/`enter`/`space`/`tab`/`f1`）、`wait`（`<= 5s`）、`refocus_game`、`ready_to_resume`、`abort`。
  - `risk_level == "high_risk"` 或非法动作/越界坐标/非法 JSON 立即熔断终止，绝不盲点。
  - 每步前检查人工取消与真实人工键鼠抢占；每步后由原任务 `verify_resumable(frame)` 独立复核，通过才交还控制权续跑。
  - 每次 AI 介入截图与决策 JSON 记录到 `runs/<run_id>/ai_recovery/`（不含任何 API Key）。

## 4. 四项任务集成边界
- `NshmFarmTask`：原有 `Recovery` 升级支持 L0/L1（含人工切窗空闲 N 秒自动切回）+ L2 AI（在 3 次 L1 耗尽或未知画面阻塞时接管，经 `FarmVision` 复核后继续当前 `completed_runs` 场次），异常/完成走统一汇报。
- `NshmDailyTask`：`OkDailyBackend` 失焦接入 L0/L1 自动切回，遇未知弹窗/阻塞接入 L2 AI 清理并经 `DailyVision` / `DailyActivityVision` 复核后原地继续或走 `resume_from_current()`，异常/完成走统一汇报。
- `NshmCartTask`：`OkCartBackend` 失焦先释放长按 `E` 再接入 L0/L1 自动切回；遮挡/异常接入 L2 AI 并经 `CartVision` 复核后继续当前 `goal`，异常/完成走统一汇报。
- `WorldChatTask`：接入 L0 人工区分与统一完成/中断汇报（不启用 L2 AI 自由点击，防止误发消息）。
