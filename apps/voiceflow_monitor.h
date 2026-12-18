#pragma once
#import <Foundation/Foundation.h>
#include <atomic>
#include <cstdint>
#include <string>

// Read/update all controls together, even during a drag followed by a track change.
struct MonitorSettings {
  int db = -18, track = 1;
  bool mute = false;
  std::uint32_t encode() const {
    return unsigned(-db) | (unsigned(track)<<6) | (unsigned(mute)<<8);
  }
  static MonitorSettings decode(std::uint32_t v) {
    return {-int(v&63), int((v>>6)&3), bool(v&256)};
  }
};
struct MonitorControls {
  std::atomic_bool stop{false};
  std::atomic_uint32_t settings{MonitorSettings{}.encode()};
  std::string render_directory; // optional explicit self-test output, never set by WebKit
  bool web=false;
  std::atomic_uint packets_in_flight{0};
  std::atomic_uint packets_dropped{0};
};
NSDictionary* VoiceFlowMonitor(MonitorControls& controls, bool silentCheck,
                              void (^progress)(NSDictionary*));
