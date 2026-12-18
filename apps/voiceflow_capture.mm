#include "voiceflow_capture.h"
#include "voiceflow_capture_pipe.h"

#import <CoreAudio/CoreAudio.h>
#import <Foundation/Foundation.h>

namespace runtime::voiceflow {
namespace {
using namespace capture_detail;

template<class T>
T property(AudioObjectID object, AudioObjectPropertySelector key) {
  const AudioObjectPropertyAddress address{key, kAudioObjectPropertyScopeGlobal,
                                           kAudioObjectPropertyElementMain};
  T value{};
  UInt32 size = sizeof(value);
  check(AudioObjectGetPropertyData(object, &address, 0, nullptr, &size, &value),
        "无法读取麦克风信息，请检查系统声音设置");
  return value;
}

AudioDeviceID default_input() {
  auto id = property<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultInputDevice);
  if (id == kAudioObjectUnknown)
    throw std::runtime_error("找不到输入设备，请连接麦克风并在系统设置中选择它");
  return id;
}

void device_changed(void* context, AudioQueueRef, AudioQueuePropertyID) {
  static_cast<CapturePipe*>(context)->fail(changed);
}
}  // namespace

struct MicCapture::Impl {
  std::shared_ptr<CapturePipe> pipe;
  AudioQueueRef queue = nullptr;
  dispatch_source_t monitor = nullptr;
  double rate = 0;
  std::string name;

  void start() {
    const auto device = default_input();
    rate = property<Float64>(device, kAudioDevicePropertyNominalSampleRate);
    NSString* label = CFBridgingRelease(property<CFStringRef>(device, kAudioObjectPropertyName));
    name = label.length ? label.UTF8String : "系统默认麦克风";
    pipe = std::make_shared<CapturePipe>(rate);
    const auto stream = format(rate);
    auto callbacks = dispatch_queue_create("org.voiceflow.stage.capture",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
    auto sink = pipe;
    check(AudioQueueNewInputWithDispatchQueue(&queue, &stream, 0, callbacks,
        ^(AudioQueueRef q, AudioQueueBufferRef buffer, const AudioTimeStamp*, UInt32,
          const AudioStreamPacketDescription*) {
          if (!sink->active.load() || sink->failure.load()) return;
          const auto bytes = buffer->mAudioDataByteSize;
          if (bytes > buffer->mAudioDataBytesCapacity || bytes % sizeof(float)) {
            sink->fail(malformed);
            return;
          }
          if (bytes) sink->push(static_cast<const float*>(buffer->mAudioData), bytes / sizeof(float));
          if (!sink->active.load() || sink->failure.load()) return;
          if (auto status = AudioQueueEnqueueBuffer(q, buffer, 0, nullptr)) sink->fail(status);
        }), "无法创建麦克风采集队列");
    // Five milliseconds per buffer leaves headroom for converter priming.
    const UInt32 bytes = UInt32(std::ceil(rate / 200.)) * sizeof(float);
    for (int i = 0; i < 6; ++i) {
      AudioQueueBufferRef buffer = nullptr;
      check(AudioQueueAllocateBuffer(queue, bytes, &buffer), "无法分配麦克风缓冲区");
      check(AudioQueueEnqueueBuffer(queue, buffer, 0, nullptr), "无法提交麦克风缓冲区");
    }
    pipe->active.store(true);
    check(AudioQueueStart(queue, nullptr), "无法启动麦克风，请检查录音权限和设备");
    // Some drivers do not publish queue-level sample-rate notifications.
    // Treat queue listeners as a fast path. Also monitor the system default
    // and the original device's rate off both the callback and read threads.
    for (auto key : {kAudioQueueProperty_CurrentDevice, kAudioQueueDeviceProperty_SampleRate})
      (void)AudioQueueAddPropertyListener(queue, key, device_changed, pipe.get());
    const double nominal = rate;
    auto unchanged = [device, nominal] {
      return default_input() == device &&
             property<Float64>(device, kAudioDevicePropertyNominalSampleRate) == nominal;
    };
    if (!unchanged()) throw std::runtime_error("启动期间麦克风设备或采样率发生变化，请重新开始");
    monitor = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
                                    dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    if (!monitor) throw std::runtime_error("无法监测麦克风设备切换");
    std::weak_ptr<CapturePipe> observer = pipe;
    dispatch_source_set_timer(monitor, dispatch_time(DISPATCH_TIME_NOW, 200 * NSEC_PER_MSEC),
                              200 * NSEC_PER_MSEC, 10 * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(monitor, ^{
      try {
        if (unchanged()) return;
      } catch (const std::exception&) {
        // A removed device may already be unreachable.
      }
      if (auto current = observer.lock()) current->fail(changed);
    });
    dispatch_resume(monitor);
    pipe->last_data = Clock::now();
  }

  void stop() noexcept {
    if (pipe) pipe->active.store(false);
    if (monitor) {
      dispatch_source_cancel(monitor);
      monitor = nullptr;
    }
    if (queue) {
      // Called only from the controlling worker, never from a queue callback.
      AudioQueueStop(queue, true);
      AudioQueueDispose(queue, true);
      queue = nullptr;
    }
    pipe.reset();
  }
};

MicCapture::MicCapture() : impl_(std::make_unique<Impl>()) {}
MicCapture::~MicCapture() { stop(); }

void MicCapture::start() {
  if (impl_->queue) throw std::logic_error("麦克风已启动");
  try { impl_->start(); }
  catch (...) { stop(); throw; }
}
std::size_t MicCapture::read(std::span<float> dst) {
  if (!impl_->queue) throw std::logic_error("麦克风未启动或已停止");
  return impl_->pipe->read(dst);
}
void MicCapture::stop() { impl_->stop(); }
std::string MicCapture::device() const { return impl_->name; }
double MicCapture::input_rate() const { return impl_->rate; }
}  // namespace runtime::voiceflow
