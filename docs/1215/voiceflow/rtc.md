# 声流 Runtime 的录音回调与本地 RTP 环回

> 该适配器属于可选扩展。当前 CMake 目标 `voiceflow_rtc_adapter` 已从核心分离；手工链接以下示例时须把 `libvoiceflow_rtc_adapter.a` 放在 `libmini_runtime.a` 前，或直接加入 `src/voiceflow_rtc.cpp`。独立核心的使用方式见 [VoiceRuntime](../runtime/README.md)。

## 这条链路能验证什么

两段仓库自带的中文合成语音按固定比例混音。发送端每 10 ms 提供一帧，Hush 在工作线程中增强，录音回调按原有节拍原位写回。两个 UDP 端点仅绑定本机 `127.0.0.1` 的临时端口，接收线程独立检查 RTP 包并按计划时刻消费。程序不访问麦克风、不创建 Agora 引擎、不使用凭据、不加入频道。

```text
合成 PCM → 录音帧回调 → CaptureBridge → StreamSession → Hush / CPU
                             ↓                       ↓
                     延迟对齐的输入副本 ← 按帧号匹配完成结果
                             ↓
                  RTP/L16 发送端 → 本机 UDP → 接收端定时消费
```

[回环程序](../../../apps/voiceflow_rtc.cpp)支持两种入口。报告的 `capture` 字段说明本次实际走了哪一条。

| 入口 | 覆盖范围 |
| --- | --- |
| `pcm_bridge` | 直接将可写 PCM16 缓冲交给 [CaptureBridge](../../../include/runtime/voiceflow_rtc.h) |
| `agora_observer_fixture` | 先通过真实 SDK 头文件声明的 `IAudioFrameObserver` 虚接口调用 [AgoraCaptureObserver](../../../include/runtime/voiceflow_rtc_agora.h)，再进入同一个桥 |

后者使用测试宿主代替 SDK 产生回调。包头、PCM 负载、本机套接字和接收时钟都是真实执行路径。Agora 引擎的注册行为、编解码、设备采集、服务端传输、声学回声消除、远端播放和音视频同步仍需在授权环境中分别验收。

## 回调与会话约定

- **格式**为单声道、16 kHz、有符号 PCM16。每回调 160 个样本。通用桥要求可写缓冲，返回时原位替换，不保留外部指针。每条采集流使用独立会话和 ID，同一桥的回调需串行。
- **固定延迟**默认为 3 个步长，即 480 个样本或 30 ms，已给 Hush 的一帧延迟留出时间。前 3 个发送时刻填静音。输入第 0 帧在发送时刻 3 交付，之后依次类推。回调不修改 SDK 的时间戳，宿主需在做音视频对齐时计入这个偏移。
- **期限**由输入释放时刻加上固定延迟得到。通用实验按绝对节拍传入计划释放时刻。观察者按本机单调时钟记录回调到达时刻。仅使用同流、同代次、同样本起点、完整且按期就绪的结果。迟到输出不补播。原始输入仍按序更新模型状态。
- **及时回退**默认用静音保护背景隐私。本次受控合成语音实验显式选择 `OnLate::AlignedInput`，恢复的是相同样本位置的混合输入。业务接入须确认是否允许发送未降噪的声音。
- **资源上限**为桥内 16 个固定槽位，另有会话自身的队列。音频回调只做有界复制、格式转换、非等待式入队和取结果。临时忙或队列满时，后续回调继续按原序尝试。若积压将覆盖未提交输入，桥报告 `needs_reset`，停止提交新输入并按策略回退，直到控制线程重置。回调不等待推理，不写磁盘或套接字。
- **停流**需要先让宿主停止回调并确认已退出。立即停流调用 `stop()`，丢弃未送出的尾部。再次 `start()` 生成新代次，旧任务完成后其结果失效。有限文件要保留尾部时，由控制线程调用 `finish()`，遇到 Busy 或 Full 可在有限时间内重试。随后用 `drain()` 每 10 ms 取一个输出，直到 End。SDK 采集停掉后如果不再提供可写缓冲，应用需要独立输出端才能交付这段尾部。

## 怎样核对环回结果

测试取两段素材的前 3.2 秒。先绕过桥和调度队列，用同一模型权重和 CPU 算子计算逐帧参考，保留末尾重建。它能检查接入、延迟和尾部对齐，不验证模型本身的听感。

| 检查 | 自动断言与计量 |
| --- | --- |
| 发送节拍 | 320 帧输入，3 个起始静音时刻。共 323 个发送时刻，首末间隔目标 3,220 ms，容差 60 ms。回调耗时单独统计，排除套接字收发 |
| 模型过载 | 在源帧 105 对应的输出节点注入 80 ms 暂停。该帧必须交付对齐原声，结束时必须已恢复增强。每帧 PCM16 与应交付分支逐样本对比 |
| 数据传输 | RTP v2，动态负载类型 96，映射为 `L16/16000/1`。每包 12 字节固定头和 320 字节大端音频，每包时间戳推进 160。特意跨越 16 位序号和 32 位时间戳回绕 |
| 受控丢包 | 发送时刻 48 与 240 故意不交给套接字。接收线程自行根据包序发现缺口，原位置补零。预期发出 321 包、收到 321 包，两个空位保留，不前移后续声音 |
| 接收端 | 按独立消费时钟设置 60 ms 固定缓冲。检查对端、SSRC、序号、时间戳、负载、迟到和输出 PCM。重复、乱序、未预期丢包或错过接收期限都会失败 |

30 ms 采集桥延迟和 60 ms 接收缓冲均为测试配置。两者相加只说明本软件链路中安排的时间偏移。环回不包含实际声卡或跨机网络时延，消费线程也没有驱动真实扬声器。程序按测试协议拒绝乱序，没有实现通用网络抖动缓冲或语音丢包补偿算法。

## 构建和复核

构建使用 C++20。通用桥不依赖 Agora。可选观察者需要单独安装的原生 SDK 头文件目录，其中包含 `IAgoraMediaEngine.h`、`AgoraMediaBase.h` 和相应依赖。本仓库不复制第三方 SDK 文件。测试宿主直接调用虚接口，不需要创建或链接 RTC 引擎。

下面给出以已编译的运行时静态库为基础的独立构建示例。从项目根目录运行，按实际构建目录设置 `RUNTIME_LIB`。静态库若尚未包含桥实现，可在链接参数中增加 `src/voiceflow_rtc.cpp`。

```sh
RUNTIME_LIB=build-app/libmini_runtime.a
clang++ -std=c++20 -O2 -Iinclude tests/voiceflow_rtc_tests.cpp \
  "$RUNTIME_LIB" -framework Foundation -framework Metal -lz -o voiceflow_rtc_tests
clang++ -std=c++20 -O2 -Iinclude -isystem "$AGORA_HEADERS" tests/voiceflow_rtc_agora.cpp \
  "$RUNTIME_LIB" -framework Foundation -framework Metal -lz -o voiceflow_rtc_agora
clang++ -std=c++20 -O2 -Iinclude -isystem "$AGORA_HEADERS" -DVOICEFLOW_AGORA_OBSERVER=1 \
  apps/voiceflow_rtc.cpp "$RUNTIME_LIB" -framework Foundation -framework Metal -lz -o voiceflow_rtc
```

不使用 Agora 时，省略第二条编译命令，并从最后一条去掉 `-isystem "$AGORA_HEADERS" -DVOICEFLOW_AGORA_OBSERVER=1`。只在指定的 M5 Pro Mac mini 上执行对应程序。

```sh
./voiceflow_rtc_tests
./voiceflow_rtc_agora
./voiceflow_rtc "$HUSH_MODEL_BUNDLE" hush-demo-target.wav hush-demo-background.wav rtc-out
```

[桥测试](../../../tests/voiceflow_rtc_tests.cpp)检查固定延迟、短流尾部、静音与原声策略、超量积压、在途重置与代次隔离。[观察者契约测试](../../../tests/voiceflow_rtc_agora.cpp)使用确定性增益节点，检查录音位置、读写模式、采样率、声道、样本数、通道隔离、时戳保持和停止后重启。实际应用接入时，宿主在入会前用 `attach(media)` 注册录音观察者，并检查返回值。退出时注销观察者、确认没有回调持有它，再重置或销毁。观察者及桥的生命周期不得短于 SDK 使用期。

输出目录中的 `rtc-summary.json` 给出统计，`rtc-frames.csv` 可逐包核对。时间按同一个单调时钟记录，单位为毫秒。未发送的两个时刻仍记录原计划发送位置和本地构包时间，接收时间记作 −1。三份 WAV 分别保留输入、准备发出的音频和接收消费结果，统一去掉起始 3 个静音时刻，方便在相同位置比较。
