# 契约：青崖书完成态标题多框拼接修复 + 世界发言私聊未读红圈提醒

## 1. 修复一：青崖书完成态标题单框截断 Bug（`daily_activity_vision.py` + `daily_task.py`）
- **根因**：`DailyActivityVision._daily_observation` 使用单框 `self._ocr(ocr, r".+", roi)` 读标题，当 PP-OCRv6 将完成态的「小镇」拆为 `'小'` 与 `'镇'` 两个框时丢失后字，导致 `completed` 为 `'小'` 引发 `无法确认「小镇」完成`。
- **方案**：
  - `DailyActivityVision.observe(self, frame, ocr=None, native_find=None, ocr_text=None)` 与 `_daily_observation(self, frame, ocr, ocr_text=None)` 新增可选 `ocr_text` 回调（接收归一化 `roi`，返回该区域内全部文字框拼接文本）；
  - 当传入 `ocr_text` 时优先用于 `self.daily.read_titles(frame, ocr_text)`，未传时保持原有单框 `self._ocr` 逻辑 100% 向后兼容；
  - `OkDailyActivityBackend` 在 `daily_task.py` 的两处 `self.task._activity_vision.observe(...)` 均传入 `ocr_text=lambda roi: self._ocr_text(frame, roi)`。

## 2. 功能二：世界发言期间私聊未读橙红圆圈检测与 1 小时重复提醒（`src/world_chat/world_chat_task.py`）
- **生效范围**：仅在 `WorldChatTask` 执行期间触发（复用 `require_world` / `monitor_world` 已采集的帧，不中断、不暂停世界发言）。
- **锚点定位（基于真实 16:9 `ok-nsh` 界面，不依赖手机截图比例）**：
  - 以现有模板区域 `box_world_tab`（`2560x1440` 下 `x=130, y=130, w=207, h=66`）为相对锚点，定位左侧导航栏第 2 个好友/私聊图标右上角：
    - `x1 = max(0, tab.x - round(tab.width * 0.24))`
    - `x2 = max(x1 + 1, tab.x - round(tab.width * 0.01))`
    - `y1 = max(0, tab.y + round(tab.height * 0.08))`
    - `y2 = min(frame_h, tab.y + round(tab.height * 0.92))`
  - 实测真机 `2560x1440`：无未读时暖色像素为 `0.00%`（`R - B <= -5`）；出现橙红光圈时暖色像素约 `27.0%`（`H_med≈9, S_med≈139, V_med≈137`）。
- **色域与防抖判定**：
  - BGR 帧转 HSV，匹配暖橙红像素：`((H <= 28) | (H >= 160)) & (S >= 80) & (V >= 90) & (R - B >= 25)`；
  - 当暖色像素占比 `>= 0.04` 且像素数 `>= max(12, round(roi_area * 0.04))` 判为单帧命中；
  - **连续 2 帧命中**确认存在未读私聊红圈；**连续 2 帧未命中**确认红圈已消除（复位提醒状态）。
- **配置与 1 小时重复提醒**：
  - `WorldChatTask.default_config` 新增 `"私聊未读提醒": True`、`"未读重复提醒间隔（分钟）": 60.0`（`config_type` 限制 `min: 1, max: 1440`）；
  - 首次确认出现未读红圈 → 立即通过 `notify_task_event` 发送通知（附带当前聊天界面截图 `frame`）；
  - 若一直未处理（红圈持续存在）→ 满设定间隔（默认 60 分钟 / 3600 秒）再次重复发送提醒；
  - 若用户处理后红圈消失（连续 2 帧未命中）→ 自动复位，后续再有新私聊红圈立即发新通知；
  - 通知发送异常绝不影响世界发言主流程。
