# 声流 Runtime 的第三方素材

## Hush 模型

模型来自 [pulp-vision/Hush](https://github.com/pulp-vision/Hush)，上游文件为 [advanced_dfnet16k_model_best_onnx.tar.gz](https://github.com/pulp-vision/Hush/blob/main/deployment/models/advanced_dfnet16k_model_best_onnx.tar.gz)。App 将同一份归档命名为 `model.tar.gz`，未修改权重。SHA-256 为 `45632ccaa82b71bb743d6caa7c78e983fe2f2790a3af7f6ec48e6ed7ba085df6`。模型作者保留相应权利。

随附 [HUSH-LICENSE.txt](HUSH-LICENSE.txt) 为[上游仓库的 Apache License 2.0 文本](https://github.com/pulp-vision/Hush/blob/main/LICENSE)。该文件说明上游仓库的许可，不能独立证明所有预训练权重、训练数据和合成语音都允许再分发。声流自行实现模型读取、推理和调度，App 不加载 ONNX Runtime。

独立浏览器版 VoiceFlow-Live.html 从同一份模型导出浮点权重，改为按节点编号索引，由声流的 JavaScript 实现执行静态图。文件格式经转换，未重新训练。该页面包含权重及两段合成语音，仅供本地演示。

## 演示语音与 Apple 平台

两段中文语音由 macOS 系统语音 Tingting 和 Meijia 合成。完整本地演示包包含原始 WAV、由其处理得到的音轨和试听网页，未打包系统语音引擎。真实麦克风录音不随包提供。应用使用系统提供的 Accelerate、Foundation、Cocoa、WebKit 和音频等框架。

完整包仅供本地演示。对外分发前需确认权重和语音的适用条款，必要时换用已获授权的素材并重新录制结果。离线回放页 index.html 包含实测指标和逐帧诊断的六条合成语音相关音轨，不含模型权重。VoiceFlowCore 源码包不含模型权重或音频。
