#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>
#include "runtime/onnx_weights.h"

namespace runtime {

// Indices always refer to the original node array, listed in dependency order.
// Shape helpers folded into the region are listed separately for diagnostics.
// inputs excludes initializers. An external consumer sees exactly outputs.
struct GraphPartition {
  std::vector<std::size_t> nodes;
  std::vector<std::size_t> shape_nodes;
  std::vector<std::string> inputs, outputs, initializers;
  std::string reason;
};

// Match a dense projection followed by an elementwise activation. The input
// contract supplies the last dimension missing from OnnxGraph's value names.
// Supports MatMul and single-group btgi,gih->btgh Einsum; the latter may
// flatten the final two dimensions without changing batch or time order.
std::vector<GraphPartition> find_projection_partitions(
    const OnnxGraph& graph, std::size_t input_width, std::size_t output_width,
    std::string* reason = nullptr);

// Hush DF requires one unambiguous 256 -> 640 projection ending in Tanh.
std::optional<GraphPartition> find_hush_df_projection(
    const OnnxGraph& graph, std::string* reason = nullptr);

}  // namespace runtime
