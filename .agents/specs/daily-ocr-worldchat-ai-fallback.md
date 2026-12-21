# 契约：青崖书 OCR 抗噪、全任务 AI 兜底扩展与世界发言无哨兵重试

## 1. 目标与约束
- **零侵入上游 `ok-script`**：严禁修改 `ok/` 源码与 `requirements.txt`。
- **AI 严格仅作兜底**：保持默认关闭；即使开启，正常执行、人工操作、L1 可恢复场景绝不调用 AI；仅在常规逻辑无法继续且属于非人工遮挡/超时异常时才触发 AI 兜底。

## 2. 修复一：青崖书标题 OCR 抗标点噪点（`src/automation/daily_vision.py`）
- `DailyVision.read_titles` 在规范化 OCR 文本时，剥离中英文标点与空白符号（仅保留汉字 `[\u4e00-\u9fff]`、英文字母与数字），使 PP-OCRv6 偶发识别出的 `拍！照`、`好·感·度` 等自动还原为 `拍照`、`好感度`，不再误触 `locked_changed`。

## 3. 修复二：扩大非人工异常的 AI 兜底覆盖（`daily_task.py`、`task_adapter.py`、`cart_task.py`）
- **`NshmDailyTask`（`src/automation/daily_task.py`）**：
  - 将可触发 AI 兜底的条件由仅限 8 个硬编码状态扩展为：除明确禁止盲试的状态（`stopped`、`claim_unverified`、`refresh_limit`、`refresh_unchanged`）与人工取消外，**所有 `DailyActivityError`（如 `moments_like`、`party_exit`、`photo_close`、`affection_return`、`town_*` 等活动页控件/页面超时）以及 `DailyError` 的页面/标题/进入/遮挡超时**均允许进入 `try_ai_recover_obstruction` 兜底，经原视觉复核后通过 `resume_from_current()` 无缝续跑。
- **`NshmFarmTask` & `NshmCartTask`**：
  - 核查并补全非人工页面超时/未知画面阻塞路径的 AI 兜底接入（例如副本 `state_timeout`/`entry_timeout`/`page_recovery`、战场 `outside`/`unreadable` 遮挡恢复），严格保证 L2 仅在 `tier == "L2_ai"` 时发 AI 自愈通知，且保留原有 `completed_runs` / `goal` 进度。

## 4. 修复三：世界发言彻底消除 `ok-script-clipboard-check-` 哨兵 + 重写重试 + AI 兜底（`src/world_chat/`）
- **彻底消灭 `ok-script-clipboard-check-...` 写入**：
  - 永远不再向系统剪贴板写入 `ok-script-clipboard-check-<uuid>` 随机乱码！
  - `粘贴后复制核对` 默认值改为 `False`（大多数场景只需每次发送前重新写入发言文字 → `Ctrl+A` → `Ctrl+V` → 视觉确认 `input_hint` 消失即输入框非空；若输入框仍为空，自动重新写入剪贴板再 `Ctrl+A` + `Ctrl+V` 重试最多 3 次）。
  - 即使用户手动将 `粘贴后复制核对` 设为 `True`，也**不写 `ok-script-clipboard-check-...` 乱码**：先重新写入 `text` → `Ctrl+A` → `Ctrl+V` → 等待输入框非空 → 仅用 `Ctrl+A` + `Ctrl+C` 读回比对 `actual == text`，若不一致或读取失败则自动重新写入 `text` 重贴（最多 3 次）后再判失败；若游戏输入框中意外残留了旧版 `ok-script-clipboard-check-` 文本，`Ctrl+A` + 重写 `text` + `Ctrl+V` 直接覆盖清除！
- **接入 `SmartRecoveryManager`（L0/L1/L2 受控兜底）**：
  - 区分人工停止/暂停（立即中止，绝不触发 AI）与非人工失焦/突发弹窗遮挡聊天界面；
  - 失焦先走 L0/L1（系统弹窗抢焦立刻切回，人工主动切窗等待空闲 N 秒切回）；
  - 若画面因突发弹窗离开世界聊天界面、或粘贴校验连续失败疑似被遮挡，在启用 AI 兜底时调用 `SmartRecoveryManager.recover_obstruction`（Prompt 明确要求**仅关闭遮挡弹窗或回到主界面/世界聊天界面，严禁点击发送按钮**），由 `WorldChatTask._detect` / `_is_main` 独立复核确认画面恢复后，由任务自身重新准备世界频道、重新写入正确发言文字并接续剩余发送次数（保留已发送计数 `sent`）。
