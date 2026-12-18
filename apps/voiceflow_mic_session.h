#pragma once

#import <Foundation/Foundation.h>
#include <atomic>

// Synchronous worker entry point. The caller owns microphone authorization.
// Fixture mode never constructs a capture device. No samples are played or saved.
NSDictionary* VoiceFlowMicSession(const std::atomic_bool& stop, bool fixture,
                                  void (^progress)(NSDictionary*));
