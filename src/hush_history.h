#pragma once
#include <memory>
#include <utility>
#include <atomic>
#include <cstddef>
namespace runtime {
// Lifetime of a row is independent of the device's queue. The last known
// good state therefore survives quarantine, asynchronous repair and reset.
struct HushHistory {
  static constexpr std::size_t stride=2112; // GRU 1280, convolution 320, spectra 512
  HushHistory(std::shared_ptr<void> storage, float* data, unsigned slot)
      :owner(std::move(storage)),base(data),index(slot){}
  std::atomic_flag in_use=ATOMIC_FLAG_INIT;
  std::shared_ptr<void> owner;
  float* base;
  unsigned index;
  float* at(unsigned bank) const {return base+bank*stride;}
};
}
