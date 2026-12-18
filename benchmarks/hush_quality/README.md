# 主讲保真与识别评测

本目录是独立评测工具，不参与声流核心库、原生应用或演示包构建。Hush 使用原始权重和声流 C++ 静态图。主讲保护直接复用应用的 `SpeechGuard`，只读取已经对齐的混合输入和模型输出。干净主讲仅用于混音和计分。

## 口径

- 三位 LibriSpeech 朗读者各取一条完整录音。每个人轮流担任主讲，另两人分别作为背景。按主讲长度裁剪或循环背景，并使背景相对主讲的均方根电平分别为 −18、−6 和 0 dB。每档 6 种有向组合，背景从录音开头开始。
- 通过 SoundFile 解码源 OGG，以 SciPy 多相滤波重采样至 16 kHz。输入核对原始 OGG 的 SHA-256。每个条件重建 Hush 会话，逐 160 个采样处理并排尾，裁回主讲有效长度。直接使用单精度浮点信号评分，不经过有损编码。
- 每个条件都测混合原声、原始 Hush 输出、主讲保护后输出。加上三条干净基线，一共 57 次独立语音识别。使用官方 Whisper `tiny.en`，英文、CPU FP32、贪心解码、温度 0，不向识别器传入原文。全程不上传音频。
- 目标词错误率 WER 为替换、插入和删除词数之和除以主讲原文词数。每档先累加编辑计数和参考词数，再计算比例。标点和大小写不计，词内撇号保留，连字符通常拆词，`to-day` 与 `today` 合并，`Mrs.` 与 `missus` 合并。未自动纠正人名或识别出的同音词。计数相同时优先少替换、再少删除。重复使用同一句话的配对不能当作独立语料。
- SI-SDR 比较去均值后的干净主讲和输出，报告每档六个条件的中位数。WER 用来观察该识别器在指定素材中的表现，听感需要单独评估。三位英文朗读者不足以推断中文通话、远场拾音或任意客户语料的表现。

## 资料来源

输入清单和录音散列见源码目录的 `benchmarks/hush_quality/corpus.json`。朗读音频来自 [LibriSpeech SLR12](https://www.openslr.org/12/)，经 [librosa/data](https://github.com/librosa/data) 提供，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。录音经重采样、混音、增强、切片与听评电平匹配。

[参考原文](references.json) 取自 Project Gutenberg。章节按照 OpenSLR 的 [raw-metadata.tar.gz](https://www.openslr.org/resources/12/raw-metadata.tar.gz) 中 `CHAPTERS.TXT` 按朗读者和章节编号匹配。用干净朗读的识别结果辅助定位开头和结尾，词形与拼写保留原著。这里的词误率受摘录边界和版本差异影响。未使用 LibriSpeech 官方逐句转写。样本 198-209-0000 在该章节索引中对应 Jane Austen 的《诺桑觉寺》第 12 章，与 librosa 的标题说明不同。

## M5 Pro 复跑

在 Documents 下新建独立工作目录，假定相邻的 `../runtime` 包含原生项目源代码和权重归档。将本工具放在工作目录的 `benchmarks/hush_quality`。使用独立 Python 3.11 环境，安装 PyTorch 2.9.0、openai-whisper 20250625、NumPy 2.2.6、SciPy 和 SoundFile 0.13.1。准确版本见实测数据的 `packages`。无需 FFmpeg，音频以数组形式传给识别器。

```sh
set -eu
SRC=../runtime
Q=benchmarks/hush_quality
BUNDLE="$SRC/build-app/models/hush-real-model.tar.gz"
CORPUS="$SRC/benchmarks/hush_quality/corpus.json"
mkdir -p quality/audio quality/models quality/tmp
export TMPDIR="$PWD/quality/tmp"
export CLANG_MODULE_CACHE_PATH="$PWD/quality/tmp/clang"
for id in 5703-47212-0000 3436-172162-0000 198-209-0000
do
  curl -fLsS --retry 3 "https://raw.githubusercontent.com/librosa/data/main/audio/$id.ogg" -o "quality/audio/$id.ogg"
done
curl -fLsS --retry 3 "$(python3 -c 'import whisper; print(whisper._MODELS["tiny.en"])')" -o quality/models/tiny.en.pt
cmake -S "$SRC" -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build --target mini_runtime --parallel 6
xcrun clang++ -std=c++20 -O3 -DNDEBUG -dynamiclib -I"$SRC/include" "$Q/render.cpp" \
  build/libmini_runtime.a -framework Foundation -framework Accelerate -framework Metal -framework CoreML -lz -o quality/render.dylib
python3 -B "$Q/quality.py" quality "$BUNDLE" "$CORPUS" quality/out
python3 -B "$Q/verify.py" quality/out/quality.json "$CORPUS"
python3 -B "$Q/blind.py" quality "$BUNDLE" "$CORPUS" quality/out/quality.json quality/out/blind.html
```

请使用新的输出目录。生成的 `quality.json` 含逐条识别结果和指标。核验器用 Python 标准库重算每条编辑距离与汇总，逐样本波形校核须以原始输入重新运行。盲听生成器在写入页面前会重新跑选中条件，逐轨核对浮点 PCM 散列。

## 盲听

仅在 M5 Pro 上保留生成的 `blind.html`。每位主讲固定配一位背景，各档取 4 秒，分别从第 1、5、9 秒开始。共 9 组片段，主讲保护版分别和混合原声、未保护的 Hush 输出对听，共 18 题。音量按片段均方根匹配，避免简单以响度判断。片段位置在不同音量档不同，盲听用于同题 A/B 比较。

每题随机安排两个版本，先听干净主讲和两版输出，再选择偏好或难以区分。答完可下载本轮 JSON，其中包括每题版本对应关系和证据文件散列。页面不预填答案、不上传结果。页面生成和功能自检均不计为人工听评。
