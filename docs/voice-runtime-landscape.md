# 语音模型与Runtime现状：是否值得继续自研

核对日期：2026-11-30。范围：代表性项目官方README、部署文档及构建依赖；未执行性能或功能对比测试。

## 1. 结论

解决音频问题的模型很多；计算引擎、流式接口和专用音频部署框架也已有成熟参照。仅凭“支持Hush、分帧、有状态会话、CPU/Metal、音频节点组合”，不足以证明新框架的差异化。

此前选题中的功能清单可以作为实现计划，不能当成竞争优势已经成立的证据。继续投入应从RTC接入的具体问题与可重复对照出发。自研计算内核保留为研究和可选执行路径；生产使用优先评估已有引擎和模型原生库。

## 2. 代表性模型及部署路径

下面列的是项目提供或明确支持的路径，不表示模型只能通过这一种方式运行。

| 任务/模型 | 官方资料中的执行方式 | 需要注意的边界 |
| --- | --- | --- |
| Hush：语音增强与背景说话人抑制 | PyTorch+DeepFilterLib；Weya NC原生库内部使用ONNX Runtime | 已有macOS ARM64库、C ABI、逐帧接口、会话与重采样；质量和性能仍需目标场景实测 |
| DeepFilterNet：语音增强 | Python/PyTorch；Rust libDF的deep-filter/C接口使用tract相关依赖 | 前后处理及流式状态同样是模型契约的一部分 |
| RNNoise：噪声抑制 | 原生C库中的DSP和RNN实现，权重导出为原生格式 | 无需强行转换为ONNX；已有直接集成方式 |
| DTLN：实时噪声抑制 | TensorFlow SavedModel、TFLite、ONNX Runtime示例 | 项目包含外部LSTM状态处理；具体导出版本和兼容性需要核对 |
| GTCRN：低复杂度语音增强 | 流式实现；可经ONNX/TensorRT部署，sherpa-onnx提供适配 | 不将项目公布的RTF直接搬到本项目硬件与音频链路 |
| Silero VAD：语音活动检测 | PyTorch、ONNX Runtime；另有社区C++与ExecuTorch示例 | VAD输出语音概率/区间，不能视为增强后的PCM音频 |
| SepFormer等：语音分离 | SpeechBrain/PyTorch | 分离模型存在离线或较大上下文设计，不因可推理就适合10 ms连续调用 |

语音活动检测、声纹、唤醒、回声消除、增强、分离是不同任务，输出及所需输入可能完全不同。模型种类多，说明有接入需求，但不能据此推导新Runtime一定有市场。

## 3. 三层必须分清

1. **模型与算法**：决定怎么增强、检测或分离，包含权重和配套前后处理。
2. **计算执行引擎**：ONNX Runtime、tract、Core ML、TFLite、TensorRT或模型原生实现等。ONNX本身是模型表示格式。
3. **流式接入框架**：输入分块、音频时间、状态生命周期、调度和输出接入。已有项目也会覆盖这一层的部分或全部职责。

同一模型可以走不同执行路径；能导出ONNX，也不代表任意执行器支持全部算子，或能正确处理流式状态、窗口及重建。Hush当前仓库的正确性修复说明这些契约具有实际工程成本，但不能说明已有实现都缺失这些能力。

## 4. 直接重叠的已有项目

| 项目 | 查到的已有能力 | 对本项目定位的影响 |
| --- | --- | --- |
| RTNeural | 轻量C++神经网络推理，明确面向实时音频；支持GRU、LSTM、卷积等层和模型状态reset | “从零写一个实时音频推理引擎”本身已有先例，需要做同任务比较 |
| tract | 现成模型执行引擎，包含将图转换为固定步长连续执行的pulsification机制 | “有状态流式图”本身也需要与既有实现比较，不能只与一次性Tensor调用比较 |
| Neutone SDK | PyTorch音频模型统一包装；变块长、采样率转换、延迟补偿、参数处理与性能分析 | “统一模型音频接口与缓冲适配”也不是未被解决的问题；其重点场景是音频工作站插件 |
| sherpa-onnx | 本地ASR、TTS、VAD、唤醒、说话人相关任务、增强与分离，多平台API | “一个框架运行多个语音模型”已有很强参照，需要确认具体RTC接入差距 |
| Hush官方部署库 | 内部ONNX Runtime，原生C ABI，多平台预编译库；独立Session、重置及逐帧处理 | 单纯把Hush跑到Mac并封装Session不构成新的部署框架优势 |

以上为范围定位，不是对这些项目未实现功能的断言。尤其不能未经验证就声称其他框架没有实时调度、没有状态管理或不支持多会话。

## 5. 哪些投入重复度高

- 继续扩大自研ONNX算子子集，用它替换成熟引擎，但拿不出特定设备上的性能、内存或包体收益。
- 只换一层模型加载与process接口，仍让每个适配器自己解决音频时间、状态和线程问题。
- 只接Hush就宣称通用语音AI框架；加一个DSP节点只能证明节点组合，不能证明第二种神经模型可接。
- 将CPU/Metal后端的存在直接作为低延迟或高性能证据。

当前自研代码有学习、理解模型契约、验证状态/布局与定位错误的价值。作为生产差异化投入，需要另一组证据。

## 6. 值得验证的框架价值

建议优先研究“面向RTC的有状态语音处理与实时资源治理”，保留框架定位，同时让成熟执行引擎、模型原生库和自研后端成为可比较的模型执行适配器。

可能有价值的目标包括：

- 对接实际RTC采集/送帧契约，统一不同模型的采样率、hop、算法延迟及事件时间。
- 在同一流内组合增强和检测，正确区分PCM、概率、语音区间等输出类型。
- 让每路会话的历史和在途任务边界明确，支持可验证的断流恢复与epoch隔离。
- 按明确的音频时效预算处理积压，限制队列/内存，提供时间对齐的回退及实际消费端度量。
- 提供真实设备、同模型同输入、持续运行及故障注入的可复现回归工具。

这些是产品假设，需要拿客户工作流和已有框架测试。若已有方案加少量适配就满足要求，应该复用或贡献上游，而不是再维护一整套计算引擎。

## 7. 建议的立项门槛

| 门槛 | 最小证据 |
| --- | --- |
| 真实需求 | 至少一项客户或内部RTC接入痛点，说明已有方案为什么不够、需要补哪些代码 |
| 多模型复用 | 两个输出和状态契约不同的真实模型，例如Hush+Silero VAD，通过公共接口组合；后端可不同 |
| 可比较收益 | 与直接接官方库、ONNX Runtime或sherpa-onnx的可行方案比较，测接入工作量、状态正确性、延迟/积压、稳态内存 |
| 可维护性 | 不需要为每个新模型同时重写算子、前后处理、调度和RTC适配；明确兼容与许可边界 |

若这些证据成立，可以继续做面向声网场景的专用框架，即使底层复用了成熟引擎也有框架级贡献。若不成立，优先把已有工作收敛为模型适配器、RTC集成包或上游改进。

两天Hackday原型可以缩小功能，但路演应说明它验证的是哪个假设；原型接口复用与生产框架竞争优势是两个验收层级。

## 8. 核对来源

- [Hush README](https://github.com/pulp-vision/Hush)：Python与原生部署入口。
- [Hush部署文档](https://github.com/pulp-vision/Hush/blob/main/deployment/README.md)：明确说明Rust共享库内部使用ONNX Runtime，以及macOS、C ABI和会话接口。
- [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) 与 [libDF依赖](https://github.com/Rikorose/DeepFilterNet/blob/main/libDF/Cargo.toml)：PyTorch、Rust工具及tract/tract-onnx/tract-pulse依赖。
- [RNNoise](https://github.com/xiph/rnnoise)：原生库、模型权重与处理示例。
- [DTLN](https://github.com/breizhn/DTLN)：SavedModel、TFLite和ONNX Runtime的实时示例。
- [GTCRN](https://github.com/Xiaobin-Rong/gtcrn)：流式实现、部署指引和sherpa-onnx适配。
- [Silero VAD](https://github.com/snakers4/silero-vad)：PyTorch/ONNX Runtime及不同语言示例。
- [SpeechBrain](https://github.com/speechbrain/speechbrain)：PyTorch语音工具箱及分离/增强模型。
- [RTNeural](https://github.com/jatinchowdhury18/RTNeural)：面向实时音频的C++推理引擎。
- [tract](https://github.com/sonos/tract)：模型执行、流式图转换与步进执行。
- [Neutone SDK](https://github.com/Neutone/neutone_sdk)：模型包装、块长/采样率转换、延迟补偿及分析工具。
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)：多任务语音本地部署与平台覆盖。

本次核对记录的是公开资料所述路径，不构成性能背书，也未完成目标SDK、设备、模型版本或许可适用性的全面验收。
