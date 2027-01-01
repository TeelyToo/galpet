# Fairy 人设档

从本机 `fairy-dsh / Fairy-DSH-main` 的 `.agent-presets/fairy/` 与 `fairy-voice` 插件提取，
整理成 galgamer 的「角色卡 + 仿真提示词」两层结构。

| 文件 | 管什么 |
|---|---|
| `character.md` | Fairy 是谁：身份、性格、两种语域、称呼、关系、反应和示例 |
| `simulation.md` | 怎么陪看：安全边界、输出协议、第一句/后续句、反 AI 味、预测规则 |
| `card.json` | SillyTavern V2 兼容导出 |
| `source/fairy_core.json` | 从原始 JSON 语料抽出的身份、语域、规则、语音规范和出处 |

## 情绪与动态眼睛

`emotion` 到 Fairy 视觉状态（`normal` / `thinking` / `comforting`）的映射在
`card.json` 的 `extensions.galgamer.mascot_state_map` 和 `galpet/ui/fairy_eye.py` 中保持一致：

- `thinking` → `thinking`（上眼睑下压）
- `sad` / `angry` / `pout` → `comforting`（眼睑轻垂）
- `neutral` / `smug` / `surprised` → `normal`

## 语音

桌宠通过 GPT-SoVITS v2Pro 合成中文语音。参考音频和情绪映射位于 `assets/voice_refs/fairy/`。权重安装方法见[主项目说明](../../README.md)。

本次已经用 251 条、19.7 分钟 Fairy 纯净片段微调完成：

- `SoVITS_weights_v2Pro/fairy_e8_s1008.pth`
- `GPT_weights_v2Pro/fairy-e10.ckpt`
- `assets/voice/tts_infer.fairy.yaml`
- `assets/voice_refs/fairy/refs.json`
- 试听文件：`data/voice_tests/fairy/`

音色目标是冷淡、AI 播报感但不过分死板；参考音频按 neutral/smug/pout/surprised/
sad/angry/thinking 分别选了播报、首席助手、否定、警告、通讯受阻、警告和分析语气。

2026-12-06：旧 `sad` 参考 `b5b107e38f801d9a.wav` 音色偏差明显，曾临时回退到普通语音。
用户试听后选定 `4fd277053849f3b3.wav`（“主人，通讯目标「般岳」此刻身处莱姆尼安空洞内，暂时无法联系。”）。
现启用它的响度校准副本 `4fd277053849f3b3_sad.wav`：原素材固定增益 +2.05 dB，语速 1.0。
同台词、同 seed 42 测得 sad 为 -20.05 LUFS、normal 为 -19.45 LUFS，相差 0.60 dB；
sad 真峰值为 -2.44 dBTP，无削波。校准仅作用于这段参考素材，沿用桌宠现有播放音量。
试听和测量记录在 `data/voice_tests/fairy/sad_candidate_20261206/`，重启桌宠后生效。

一个现成的线索：`fairy_behavior_rules.json` 里有 45 条带 `voice_path` 的 Fairy 官方台词，
指向 ZZZ 的中文语音包（`External_Cn_5`、`72107`、`10112` 等）和片段哈希。用
`tools/catalog_fairy_voice.py` 可以导出清单，再从本机
`ZenlessZoneZero_Data/StreamingAssets/Audio/Windows/Full/Cn/*.pck` 提取对应片段；
这些语音包是干燥人声，比过场 `.usm` 干净。

## 版权与分发边界

`source/fairy_core.json` 是对官方台词语料的派生摘要。《绝区零》剧情文本、角色资料和官方素材
版权归其权利人所有；这些文件仅供本机个人研究使用，不要随 galgamer 对外分发，也不要在公开仓库中
包含原始语料或 TTS 权重。
