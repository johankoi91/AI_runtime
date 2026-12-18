#pragma once

#import <Foundation/Foundation.h>
#include <atomic>

// Run synchronously on a worker, never on the WebKit thread. All inputs
// are fixed bundle resources. The progress block runs on this same worker.
NSDictionary* VoiceFlowLive(int streams, const std::atomic_bool& cancel,
                            void (^progress)(NSDictionary*));

struct VoiceFlowLoad {
  std::atomic_bool stop{false};
  std::atomic<int> requested{0};  // zero follows the scripted demand curve
  std::atomic_uint pressure{0};
  std::atomic_uint memory_pressure{0};  // each change starts/restarts a 3 s copy pulse
  std::atomic_bool rotate{false};  // only qualified paths; never force an unsafe result
  bool fixed_workers=false;
  bool inject_gap=false;  // CLI self-test only, never set by the page.
  int recovery_mode=0;  // CLI: 1 = full computation, 2 = prune expired steps.
};

NSDictionary* VoiceFlowElastic(VoiceFlowLoad& controls, void (^progress)(NSDictionary*));
