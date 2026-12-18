#include "runtime/detail/hush_topology.h"

#include <bit>
#include <cstdint>
#include <string_view>

#include "runtime/hush_model.h"

namespace runtime {
namespace {

// FNV-1a over the parsed model contract. All integers are little-endian u64,
// strings and lists have explicit lengths, and constant floats use IEEE bits.
// Never hash pointer values, object padding, native size_t or std::hash output.
// This identifies a compiled layout, not the authenticity of a model bundle.
struct Fingerprint {
  std::uint64_t value = 14695981039346656037ULL;

  void byte(std::uint8_t b) { value = (value ^ b) * 1099511628211ULL; }
  void integer(std::uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) {
      byte(static_cast<std::uint8_t>(v));
      v >>= 8;
    }
  }
  void text(std::string_view name) {
    integer(name.size());
    for (unsigned char b : name) byte(b);
  }
  void names(const std::vector<std::string>& list) {
    integer(list.size());
    for (const auto& name : list) text(name);
  }
  void tensor(const WeightTensor& t, bool constant) {
    text(t.name);
    integer(t.shape.size());
    for (auto dim : t.shape) integer(dim);
    integer(t.values.size());
    if (constant)
      for (float v : t.values) integer(std::bit_cast<std::uint32_t>(v));
  }
};

std::uint64_t fingerprint(const OnnxGraph& graph) {
  Fingerprint hash;
  hash.text(graph.name);
  hash.names(graph.inputs);
  hash.names(graph.outputs);
  hash.integer(graph.nodes.size());
  for (const auto& node : graph.nodes) {
    hash.text(node.name);
    hash.text(node.op_type);
    hash.names(node.inputs);
    hash.names(node.outputs);
    hash.integer(node.attributes.size());
    for (const auto& attr : node.attributes) {
      hash.text(attr.name);
      hash.integer(attr.integer);
      hash.integer(attr.integers.size());
      for (auto n : attr.integers) hash.integer(n);
      hash.text(attr.string);
      hash.byte(attr.has_tensor);
      hash.tensor(attr.tensor, true);
    }
  }
  // In this export all 25 + 24 + 13 initializers are learned weights or
  // biases. Shape, count, order and use sites must match, but training may
  // change the coefficients. Every structural constant lives on a node.
  hash.integer(graph.initializers.size());
  for (const auto& t : graph.initializers) hash.tensor(t, false);
  return hash.value;
}

}  // namespace

bool matches_hush_topology(const HushModel& model) {
  const auto& c = model.config;
  if (c.sample_rate != 16000 || c.fft_size != 320 || c.hop_size != 160 ||
      c.erb_bands != 32 || c.min_nb_erb_freqs != 2 || c.df_bins != 64 ||
      c.df_order != 5 || c.norm_tau != 1.f)
    return false;
  // Also guard the source configuration, including lookahead and other
  // settings that the generic HushConfig parser currently does not expose.
  Fingerprint config;
  config.text(model.config_ini);
  return config.value == 0xadcb16f8a1c6b2cbULL &&
         fingerprint(model.encoder) == 0xa7acd7903682e81cULL &&
         fingerprint(model.erb_decoder) == 0xa5c00e22872e70edULL &&
         fingerprint(model.df_decoder) == 0x51c722ca0e60ced4ULL;
}

}  // namespace runtime
