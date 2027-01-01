# Galpet v0.2 · Fairy 游戏陪玩桌宠

Fairy 是一只会动的机械眼。你玩游戏时，她可以读到角色名和对白，按游戏记住剧情。接上 AI 后，你可以问她「刚才那个人为什么要走？」，她也会在剧情停顿时主动搭话。

**OCR 就是从画面里提取文字。** Galpet 在你的电脑上用 RapidOCR 从游戏截图中提取角色名和台词。启用 AI 聊天后，Galpet 会把相关文字发给聊天模型，**不会把截图发给模型识别**。

**第一次用，先让 Fairy 出现在桌面上。** 这一步不用注册 GitHub，不用买 API Key，也不用装语音软件。

| 想做到什么 | 需要准备什么 |
| --- | --- |
| 看到桌宠、记录游戏对白 | 64 位 Windows 电脑、Python，首次安装和识别需要联网 |
| [和 Fairy 文字聊天](#chat) | 再准备一个 AI 服务的 API Key，可能产生费用 |
| [听到 Fairy 的声音](#进阶选项) | 先确认文字聊天能用，再装本地语音服务 |

## 第一步　下载并解压

1. **[点这里下载 Galpet 压缩包](https://github.com/TeelyToo/galpet/archive/refs/heads/main.zip)**。也可以点本页上方绿色的 **Code → Download ZIP**。
2. 右键下载好的 `galpet-main.zip`，选「全部解压缩」。把它放在自己能找到、以后也不会随手删除的文件夹里。
3. 打开解压后的文件夹，如果里面还有同名文件夹就继续打开，直到**同时看到** `start_pet.bat`、`requirements.txt` 和 `config.example.toml`。下文说的「桌宠文件夹」就是这里。先别双击启动。

> 找不到后缀名？在文件资源管理器里点「查看 → 显示 → 文件扩展名」。Windows 10 可以直接在「查看」里勾选「文件扩展名」。

## 第二步　安装并启动

**装 Python。** 已经装好 64 位 Python 3.10 或 3.11 的人可以跳过。如果还没安装，请打开 [Python 3.11 的官方下载页](https://www.python.org/downloads/release/python-3119/#files)，在 Files 表格里点 **Windows installer (64-bit)**。打开安装包，勾选 **Add python.exe to PATH**，再点 **Install Now**。安装完成后点 Close。

**打开命令窗口。** 回到桌宠文件夹，点一下窗口顶部显示文件夹路径的地址栏，输入 `cmd`，按回车。注意别输到右边的搜索框里。

**检查版本。** 输入 `python --version` 并按回车。看到 `Python 3.10` 或 `Python 3.11` 开头的版本号就可以继续。如果弹出商店或显示其他版本，先看[常见问题](#常见问题)。

**安装组件。** 复制下面这一行，粘贴到命令窗口，按回车。

```bat
python -m venv .venv
```

这一步会创建 `.venv` 文件夹。没有消息也正常。等窗口再次出现以 `>` 结尾的路径，复制下面这一行，按回车。

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

这行命令会联网下载文件，可能要等几分钟。第一次装好通常会看到 `Successfully installed`，重复安装时可能显示 `Requirement already satisfied`。没有 `ERROR` 并且再次看到 `>` 后，可以关掉这个窗口。

**启动 Fairy。** 双击桌宠文件夹里的 `start_pet.bat`。第一次启动会自动生成 `config.toml`。出现选游戏窗口后，保留默认的「绝区零」并点「确定」，即使没装这款游戏，也可以先试一下。

**屏幕右下角出现会动的机械眼，就装好了。** 运行时把黑色窗口最小化即可。左键拖动机械眼可以移位置，按住 Ctrl 滚动鼠标滚轮可以缩放。退出时右键机械眼，选「退出桌宠」。

**以后只需双击 `start_pet.bat`。** 不用再装一遍，也不用重新复制配置。

## 第三步　让 Fairy 读到游戏对白

先打开游戏，建议用窗口或无边框模式。让游戏停在能看清**角色名和完整台词**的画面，别最小化。

### 玩《绝区零》时，直接选游戏

**《绝区零》已单独适配，默认不用框选。** 启动时选「绝区零」即可，普通对话框和底部带圆点的字幕都有预设。已经选了其他游戏，可以右键机械眼，点「选择游戏」切回来。如果以前手动框过，右键选「恢复默认识别区域」就能重新使用预设。

### 玩其他游戏时，第一次需要手动框选

1. 右键机械眼，点「添加游戏 (.exe)...」。选中游戏本体的 `.exe` 文件，保留自动填写的 ID，点「保存并进入」。已经添加过的游戏，直接从「选择游戏」里选。
2. 把机械眼拖到不会挡住台词的地方。右键机械眼，选「手动框选识别区域」。
3. 按住鼠标左键拖出一个框，把**角色名和整段台词一起框进去**，四边留一点空白。松手就会为这款游戏保存，下次不用重新框。按 Esc 可以取消，框错了可以重复第 2、3 步。

### 怎么知道识别成功了？

点一下游戏窗口，让它回到最前面。第一次识别需要联网下载文字识别模型，等加载完成后，慢慢翻几句新对白。

右键机械眼，选「打开调试台」，在浏览器里点「原文事件」。**能看到刚才的台词，就说明文字提取成功了。** 没有配置聊天时，Fairy 只记录对白，不会主动回复。

<details>
<summary>找不到游戏的 .exe，或者看不到对白？</summary>

- **找游戏本体**　游戏运行时按 Ctrl + Shift + Esc 打开任务管理器，右键正在运行的游戏进程，选「打开文件所在的位置」。记下选中的文件和位置。添加游戏时选这个文件，避开桌面快捷方式和启动器。
- **看 OCR 状态**　右键机械眼。「等待游戏」通常表示游戏没开或程序选错了。「等待游戏前台」表示需要点回游戏。「已暂停」可以点击该项恢复。「加载模型」时先等下载完成。
- **名字或台词只读到一半**　重新框选，检查名字和最长的一行台词有没有贴到框的边缘。
- **仍然没记录**　试几句有名字的普通对白。只有旁白、菜单文字或没有说话人名字的字幕可能会被跳过。下载中断时，检查网络后右键选「重启 OCR 采集器」。
- **一直在加载模型**　如果 `data\ocr` 里的日志出现 `Download failed`，退出桌宠，从 RapidOCR 的模型库下载 [检测模型](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx) 和 [识别模型](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx)。把两个 `.onnx` 文件按原名放到桌宠文件夹下的 `data\models\rapidocr`，再启动。

</details>

<a id="chat"></a>

## 第四步　让 Fairy 回答你（可选）

如果你在气泡里输入文字后看到「未配置 API Key」，说明还没接上 AI。可以先用下面的 DeepSeek 示例，也可以选后面的 Gemini 或其他兼容服务。**只选一种。**

> **先了解费用和隐私。** API Key 是服务商发给程序用的密钥。启用聊天后，启动预热、主动搭话和整理记忆也可能调用 API。请先查看服务商的收费规则。截图在本机识别，提问、识别出的剧情文字和相关记忆可能发给你配置的模型服务。请勿公开密钥、配置文件或调试台截图。

### 1. 让 Windows 记住密钥

1. 右键机械眼，选「退出桌宠」。下面以 DeepSeek 为例。打开 [DeepSeek 的 API Key 页面](https://platform.deepseek.com/api_keys)，登录并创建密钥，确认账号有可用额度。[查看模型与计费](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)
2. 按 Windows 键，搜索「环境变量」，打开「编辑帐户的环境变量」。如果打开的是「系统属性」，再点下面的「环境变量」。
3. 在上半部分「用户变量」点「新建」。变量名填 `GALPET_API_KEY`，变量值粘贴刚才的密钥，**不要加引号**。如果已有同名变量，选中它点「编辑」。一路点「确定」。

### 2. 告诉桌宠用哪个模型

在桌宠文件夹里右键 **`config.toml`**，选择「打开方式 → 记事本」。如果只看到 `config.example.toml`，先按第二步启动一次，程序会帮你生成要编辑的文件。

用 DeepSeek 时，选中**第一行 `[llm]` 到 `api_key_env` 这一行**，用下面的整段内容替换。保留 `[games.zzz]` 和后面的所有设置。按 Ctrl + S 保存。

```toml
[llm]
provider = "deepseek"
base_url = "https://api.deepseek.com"
text_model = "deepseek-flash"
api_key_env = "GALPET_API_KEY"
disable_thinking = true
```

`api_key_env` 这一行保持原样，程序会按这个名字去 Windows 读取密钥。

<details>
<summary>我用的是 Google Gemini 或其他兼容服务</summary>

**Gemini**　用 [Google AI Studio](https://aistudio.google.com/apikey) 创建的密钥设置上面的用户变量，把 `[llm]` 一段换成下面的内容。若账号没有这个模型，请从 [Gemini 模型列表](https://ai.google.dev/gemini-api/docs/models) 选择支持文本对话和工具调用的模型，替换 `gemini_model`。

```toml
[llm]
provider = "gemini"
base_url = ""
text_model = ""
gemini_model = "gemini-3.5-flash-lite"
api_key_env = "GALPET_API_KEY"
```

**其他 OpenAI 兼容服务**　用该服务自己的密钥。保留原示例的 `provider = "openai"`，把服务商提供的接口基础地址填入 `base_url`，模型 ID 填入 `text_model`。如果地址带 `/v1` 就保留它。程序会自动追加 `/chat/completions`，不要重复填写。

</details>

### 3. 试着问一句

重新双击 `start_pet.bat`，选好游戏。单击气泡或右键选「在气泡里输入」，输入「你好，今天一起玩吧！」，按 Enter。**看到文字回复就说明聊天成功了。没有声音也正常。** Shift + Enter 换行，Esc 取消输入，右键「打断当前回复」可以让 Fairy 停下来。

## 常见问题

| 遇到的情况 | 可以这样处理 |
| --- | --- |
| 输入 `python` 后跳出商店，或提示找不到命令 | 关掉原来的命令窗口，确认安装 Python 时勾选了 PATH。重新打开 `cmd`，输入 `python --version` 检查。若装了多个版本，用 `py -3.11 -m venv .venv` 创建环境。装的是 3.10 就改成 `-3.10`。 |
| 找不到 `requirements.txt` | 在命令窗口输入 `dir`。如果看不到 `start_pet.bat`，请回到第一步找到正确的文件夹，在那里重新打开 `cmd`。 |
| 双击后显示 `Create the Python environment first` 或 `No module named ...` | 安装还没完成，或移动文件夹后环境已失效。在现在的桌宠文件夹里重新执行第二步的两行命令。 |
| 安装时反复出现 `SSL`、`Retrying` 或 `timed out` | 先检查网络和代理设置。换个能正常下载的网络，重试 `pip install` 那行。下载很慢时，在命令末尾加一个空格和 `--timeout 120 --retries 5`。若同时出现 `No matching distribution`，先解决前面的网络错误。 |
| 气泡仍显示「未配置 API Key」 | 检查变量名、模型名和接口地址，确认改的是 `config.toml`。退出后从文件夹重新双击启动，别从设置变量之前打开的终端启动。 |
| 改完配置后启动报错 | 检查是否重复写了 `[llm]`、用了中文引号，或误存成 `config.toml.txt`。先备份自己的文件，再对照 `config.example.toml` 修正。 |

**换电脑或更新版本前**，先退出桌宠，备份 `config.toml` 和整个 `data` 文件夹。前者保存游戏列表和设置，后者包含各游戏的记忆、识别框等。新目录重新安装组件，再把备份放回新桌宠文件夹。换电脑还要重新设置用户变量。别把自己的配置和存档上传到公开仓库。

## 进阶选项

<details>
<summary>让 Fairy 开口说话（可选，需要额外下载）</summary>

先确认文字聊天已经成功。下面用 Windows 版 GPT-SoVITS v2Pro 举例，项目自带的语音配置使用 NVIDIA 显卡的 CUDA。没有合适的运行环境，可以继续用文字版。

1. **准备语音软件。** 按 [GPT-SoVITS 官方中文说明](https://github.com/RVC-Boss/GPT-SoVITS/blob/main/docs/cn/README.md) 下载支持 v2Pro 的 Windows 整合包，解压并确认已准备好 [v2Pro 预训练模型](https://github.com/RVC-Boss/GPT-SoVITS#v2pro-release-notes)。找到能同时看见 `api_v2.py`、`runtime` 和 `GPT_SoVITS` 的文件夹。下面称它为「语音文件夹」，它和桌宠文件夹是分开的。
2. **下载 Fairy 的两个声音文件。** 网页 ZIP 里的同名文件可能只有 134 字节，不能直接使用。点击下表中的文件名下载，把下载好的大文件放进语音文件夹下对应的子文件夹。子文件夹不存在就按表中的名字新建，文件名不要带 `(1)`。

| 下载文件 | 大小约 | 放在语音文件夹里的哪个位置 |
| --- | ---: | --- |
| [fairy-e10.ckpt](https://media.githubusercontent.com/media/TeelyToo/galpet/main/assets/voice_weights/fairy/GPT_weights_v2Pro/fairy-e10.ckpt) | 148 MiB | `GPT_weights_v2Pro\fairy-e10.ckpt` |
| [fairy_e8_s1008.pth](https://media.githubusercontent.com/media/TeelyToo/galpet/main/assets/voice_weights/fairy/SoVITS_weights_v2Pro/fairy_e8_s1008.pth) | 129 MiB | `SoVITS_weights_v2Pro\fairy_e8_s1008.pth` |

3. **连接桌宠。** 退出桌宠，回到桌宠文件夹，打开 `config.toml`。找到已有的 `[voice]`，只改下面两行。假如 `api_v2.py` 在 `D:\Apps\GPT-SoVITS` 里面，就这样填。请改成自己的文件夹路径，路径里的斜杠用 `/`。

```toml
auto_start = true
server_dir = "D:/Apps/GPT-SoVITS"
```

4. **试听。** 保存并重启桌宠，等语音服务加载后，再让 Fairy 说一句新话。只有文字时请检查右键菜单里的音量、`runtime\python.exe` 是否存在、两个文件的大小和位置。启动日志在桌宠文件夹的 `data\voice_server.log`，主日志在 `data\galpet.log`。

已有运行中的本地语音服务时，保留 `auto_start = false`，在 `[characters.fairy]` 中填写 `endpoint`，例如 `http://127.0.0.1:9880`。程序会追加 `/tts`。默认使用 e10 + e8，e6 为备用配置，初次安装不用下载。参考录音已放在 `assets\voice_refs\fairy`。

</details>

<details>
<summary>在配置文件里添加游戏、查看存档位置</summary>

想手动添加游戏，可以在 `config.toml` 末尾添加以下内容。把 `my_game` 换成未使用的游戏 ID，把 `MyGame.exe` 换成真实进程名。ID 用小写字母开头，只用小写字母、数字、下划线和连字符。

```toml
[games.my_game]
title = "我的游戏"
process = "MyGame.exe"
```

每款游戏的记忆和框选区域分别保存在 `data\games\<游戏ID>\memory.sqlite3` 和 `data\games\<游戏ID>\ocr_region.json`。换游戏可以右键机械眼选「选择游戏」。

</details>
