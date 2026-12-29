# ok-nsh

基于 [ok-script](https://ok-script.com/docs/)（`ok-script-app` 官方模板）构建的《逆水寒手游》桌面版（`nshm.exe`）专用自动化程序。

## 内置脚本任务

所有脚本均已集成为主程序原生任务，启动后直接显示在「任务」主界面，运行目标已锁定为 `nshm.exe`（优先使用 `BitBlt_RenderFull` / `WGC` 后台截图 + `Pynput` / `PyDirect` 输入）：

1. **千蛊迷阵自动刷副本**（`src/automation/task_adapter.py` · `NshmFarmTask`）
   - 自动匹配进入团队、W 前进与 Tab 寻敌、长按自动攻击、复活恢复与多场循环，支持完成后返回主界面。
2. **青崖书自动每日任务**（`src/automation/daily_task.py` · `NshmDailyTask`）
   - 自动识别当前界面接续日课、保留并领取已完成卡片奖励、自动筛选目标日课并完成朋友圈/好感度/派对/小镇等日常及周课领奖。
3. **八荒会战自动攻击辎重车**（`src/automation/cart_task.py` · `NshmCartTask`）
   - Tab 搜索并识别顶部目标血条的「辎重车」，自动长按攻击并监控战场金戈点，达标后自动停止。
4. **自动激情战场**（`src/automation/battlefield_task.py` · `NshmBattlefieldTask`）
   - 自动进入竞技激情战场匹配并空格就位；开战倒计时结束后 W+Tab 寻敌，锁定敌人后松开移动并持续按住 E，失锁后 WASD+Tab 搜敌，自动接受再起并在结算后等待下一场匹配。
5. **世界频道自动发言**（`src/world_chat/world_chat_task.py` · `WorldChatTask`）
   - 自动切换并确认世界频道，借助安全剪贴板桥粘贴并核对文本，支持有限次数或持续按间隔发送，失焦/离开聊天立即停止并恢复剪贴板。

## 目录结构

```text
ok-nsh/
├── main.py                       # 正式 GUI 入口
├── main_debug.py                 # 调试 GUI 入口（debug=True）
├── start_mcp.py                  # 无头 MCP 调试入口
├── run_app.ps1                   # 本地一键启动（自动优先 .venv，其次复用本地 ok-script-app Python 3.12）
├── run_tests.ps1                 # 本地一键运行全部离线回归测试
├── pyappify.yml                  # PyAppify Windows 安装包配置
├── pyproject.toml                # 项目依赖声明
├── requirements.txt              # 锁定依赖清单（--no-deps 安装）
├── deploy.txt                    # 打包与更新库同步清单
├── .github/workflows/build.yml   # 推送 v* Tag 自动测试、打包并发布 GitHub Release
├── src/
│   ├── config.py                 # 逆水寒专用应用配置
│   ├── globals.py                # 全局对象
│   ├── automation/               # 刷副本 / 日课 / 辎重车核心逻辑
│   └── world_chat/               # 世界频道自动发言核心逻辑
├── assets/
│   ├── templates/                # 合并后的原生 ok-script 拆分模板（27 张）
│   ├── nshm_features/            # 副本与日课特征素材及 farm_vision.json
│   └── daily_steps/              # 日课活动步骤素材
├── ok_templates/                 # 原始完整参考截图与 COCO 标注（已忽略，不随打包发布）
├── configs/                      # 本地任务参数（已忽略，不提交到仓库）
└── tests/                        # 离线回归测试与 fixtures
```

## 本地运行与测试

### 直接复用本机已有的 `ok-script-app` Python 3.12 环境

```powershell
# 启动正式界面
.\run_app.ps1

# 启动调试界面
.\run_app.ps1 -DebugMode

# 启动无头 MCP 服务（默认 8765 端口）
.\run_app.ps1 -Mcp

# 运行全部离线回归测试
.\run_tests.ps1
```

### 使用独立虚拟环境（标准方式）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://pypi.org/simple/ --upgrade pip
python -m pip install --index-url https://pypi.org/simple/ --no-deps --upgrade -r requirements.txt
python main_debug.py
```

## 后续打包与发布（Windows `.exe` 安装包）

本项目已按照 `ok-script-app` 官方规范配好 **PyAppify + GitHub Actions** 全自动打包链路：

1. 将 `icons/icon.png` 和 `icons/icon.ico` 替换为你自己的逆水寒应用图标（可选）。
2. 修改 `pyappify.yml` 中的 `git_url`，替换 `YOUR_GITHUB_USER` 为你自己的 GitHub 用户名。
3. 推送代码到 GitHub 后，打上 `v` 开头的版本标签即可自动触发云端测试与打包：

```bash
git init
git add .
git commit -m "feat: initialize ok-nsh"
git remote add origin https://github.com/mxypb/ok-nsh.git
git push -u origin main

git tag v0.1.0
git push origin v0.1.0
```

也可以在 GitHub 仓库的 **Actions -> Build -> Run workflow** 页面手动点击触发一次试打包，构建产物会在 Artifact（以及 Tag 触发时的 GitHub Release）中生成 `ok-nsh-win32-Release-setup-<版本号>.exe`。
