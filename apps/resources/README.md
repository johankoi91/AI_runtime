# 内置语音素材

两段 16 kHz 单声道 PCM16 中文合成语音由 macOS 生成，既用于实时混音，也用于可重复的模型测试。每路在循环边界做短淡化，改变背景增益时两条音轨继续前进。

| 文件 | 角色 | 系统语音 |
| --- | --- | --- |
| `hush-demo-target.wav` | 主讲 | Tingting |
| `hush-demo-background.wav` | 背景 | Meijia |

实时增强可把背景相对主讲调到 −30 至 0 dB。默认 −18 dB。0 dB 时两路的整段均方根电平相等。素材不含真实通话或用户录音。音频和原始模型的校验值见[摘要](assets.sha256)，使用范围见[第三方说明](THIRD_PARTY_NOTICES.md)。
