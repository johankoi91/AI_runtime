#pragma once

namespace runtime {
struct HushModel;

// Conservative guard for the fixed Hush CPU plan. Evaluate once while building
// a plan, then keep the model immutable. Unknown layouts use the generic path.
bool matches_hush_topology(const HushModel& model);

}  // namespace runtime
