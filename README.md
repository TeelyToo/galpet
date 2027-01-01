# Galpet v0.2

Galpet 是 Windows 游戏陪玩桌宠。Fairy 以动态机械眼的形象陪你玩游戏，识别前台游戏窗口里的对白，记住已读剧情，并和你聊天。

这一版可以直接选择游戏的 `.exe` 添加游戏，分别保存识别区域和剧情记忆。桌宠会在剧情停顿或新角色登场时搭话，连续几次没得到回应就会减少打扰。聊天支持 OpenAI 兼容接口和原生 Gemini 接口，可边生成回复边播放语音。

## 快速启动（Windows）

1. 安装 Python 3.10 或 3.11。下载并解压本仓库，在项目目录打开 PowerShell，运行：

   ```powershell
   py -3.10 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   Copy-Item config.example.toml config.toml
   ```

   使用 Python 3.11 时，把 `-3.10` 改成 `-3.11`。

2. 双击 `start_pet.bat`，选择游戏并切回游戏窗口。RapidOCR 随依赖安装，首次识别会自动下载所需模型到 `data/models/rapidocr/`。换电脑或移动项目目录时，OCR 无须绑定路径。
3. 想聊天时，把 API Key 存为 Windows 用户环境变量 `GALPET_API_KEY`，再编辑本机 `config.toml` 的 `[llm]` 段。使用 OpenAI 兼容接口时，填写 `base_url` 和 `text_model`。使用原生 Gemini 接口时，设为 `provider = "gemini"`，填写 `gemini_model`，将 `base_url` 和 `text_model` 留空即可使用默认服务地址。OCR 可以独立使用。
4. 重新启动桌宠后，单击气泡或右键选择「在气泡里输入」。按 Enter 发送，Shift+Enter 换行，Esc 取消。想停止当前回复时，右键选择「打断当前回复」。

## 添加游戏

支持直接可视化添加，无须手改配置文件：

- **启动时**：在选游戏窗口点击左下角「添加游戏 (.exe)...」，像 Windows 打开文件一样浏览并选中游戏主程序 `.exe`。
- **运行中**：右键桌宠菜单，直接点击「＋ 添加游戏 (.exe)...」（或在「选择游戏」窗口里点添加）。

选中 `.exe` 后会自动推导游戏显示名称和独立 ID（可直接回车确认，也可改名），保存写入本机 `config.toml` 并立即进入该游戏。如果该程序已添加过，会直接切换到已有配置。

也仍支持手动编辑 `config.toml` 添加（每款游戏使用一个由小写字母、数字、下划线或连字符组成的 ID）：

```toml
[games.my_game]
title = "我的游戏"
process = "MyGame.exe"
```

游戏记忆与 OCR 识别区域按游戏独立存放，互不混用：
- 记忆数据库：`data/games/<游戏ID>/memory.sqlite3`
- 手动框选的 OCR 区域：`data/games/<游戏ID>/ocr_region.json`（绝区零默认保留其专属双布局预设，不受其他游戏框选影响）

从旧版升级时，首次选择游戏会自动导入旧库中属于该 OCR 游戏的剧情和对话，并自动迁移旧的 OCR 区域设置。

进游戏后，右键桌宠可切换游戏或暂停 OCR。识别范围不合适时，选「手动框选识别区域」，把角色名和完整台词一起框进去。

右键桌宠选「打开调试台」，可在本机浏览器查看当前游戏的剧情记忆、对话轨迹、语音耗时和 OCR 状态。

## 录制 Fairy 自我介绍

此功能需要在本机提前准备 `data/recordings/fairy/intro.json` 及其引用的 WAV 文件。仓库不包含这组预录素材。

录制 Fairy 与游戏风景的视频时，可右键桌宠选择「播放预录介绍（约40秒）」；也可在桌宠运行时双击 `play_fairy_intro.bat`。点击后留 3 秒切回游戏，桌宠逐句显示台词并播放已准备好的音频。播完保持安静，右键选择「结束录制模式」恢复主动搭话。介绍音频、台词和字幕保存在 `data/recordings/fairy/`；播放时直接读取本地音频。

## 启用语音（可选）

1. 下载并安装带 `api_v2.py` 的 GPT-SoVITS v2Pro，按官方说明准备 v2Pro 预训练模型。装好前可以先用桌宠和 OCR。[下载与安装](https://github.com/RVC-Boss/GPT-SoVITS#installation) · [v2Pro 模型说明](https://github.com/RVC-Boss/GPT-SoVITS#v2pro-release-notes)
2. 在本机 `config.toml` 的现有 `[voice]` 段中改这两项。`server_dir` 填包含 `api_v2.py` 的目录。Windows 整合包一般使用默认的 `runtime/python.exe`。自行安装环境时，还需把 `server_python` 填成 GPT-SoVITS 环境的 Python 路径。

   ```toml
   auto_start = true
   server_dir = "D:/Apps/GPT-SoVITS"
   ```

3. 安装 [Git LFS](https://git-lfs.com/)，运行 `git lfs install`，再用 `git clone https://github.com/TeelyToo/galpet.git` 克隆仓库，自动下载 Fairy 微调权重。已有 Git 仓库时，在仓库目录运行 `git lfs pull` 即可。建议通过 Git 克隆获取完整权重，ZIP 包中的 LFS 文件可能只是指针。

4. 把 `assets/voice_weights/fairy/GPT_weights_v2Pro/` 和 `assets/voice_weights/fairy/SoVITS_weights_v2Pro/` 内的权重分别复制到 GPT-SoVITS 安装目录下的同名文件夹，再重启桌宠。Fairy 的参考音频由 `assets/voice_refs/fairy/refs.json` 按情绪选择。

Fairy 默认使用 e10 GPT + e8 SoVITS，另附 e6 SoVITS 供备用配置使用。若权重用了其他文件名或目录，再改 `assets/voice/` 中对应 YAML 的 `custom.t2s_weights_path` 和 `custom.vits_weights_path`。相对路径从 `server_dir` 算起。

| 角色 | 配置文件 | GPT 权重 | SoVITS 权重 |
| --- | --- | --- | --- |
| Fairy | `tts_infer.fairy.yaml` | `GPT_weights_v2Pro/fairy-e10.ckpt` | `SoVITS_weights_v2Pro/fairy_e8_s1008.pth` |
| Fairy（e6 备用） | `tts_infer.fairy_e6.yaml` | `GPT_weights_v2Pro/fairy-e10.ckpt` | `SoVITS_weights_v2Pro/fairy_e6_s756.pth` |

已有运行中的语音服务时，可保留 `auto_start = false`，在 `[characters.fairy]` 填写 `endpoint`。语音启动失败时可查看 `data/voice_server.log`。

语音缓存默认最多 128 MiB，七天未使用会删除。日志会轮转，OCR 模型保存在本机。程序只向配置的聊天接口发送文本，截图用于本地 OCR。
