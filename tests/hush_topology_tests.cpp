#include "runtime/detail/hush_topology.h"
#include "runtime/hush_model.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using namespace runtime;

void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

void test(HushModel& model) {
  require(matches_hush_topology(model), "reference Hush export must match the static plan");
  require(!matches_hush_topology(HushModel{}), "empty model accepted");
  int rejected = 0, constants = 0, weights = 0;
  auto reject = [&](const std::string& label) {
    require(!matches_hush_topology(model), "accepted changed " + label);
    ++rejected;
  };
  auto modify = [&](auto& field, auto replacement, const std::string& label) {
    auto saved = std::exchange(field, std::move(replacement));
    reject(label);
    field = std::move(saved);
  };

  auto& c = model.config;
  for (auto* dim : {&c.sample_rate, &c.fft_size, &c.hop_size, &c.erb_bands,
                    &c.min_nb_erb_freqs, &c.df_bins, &c.df_order})
    modify(*dim, *dim + 1, "configuration dimension");
  modify(c.norm_tau, .5f, "normalization time constant");
  modify(model.config_ini, model.config_ini + "\nconv_lookahead = 1\n", "source configuration");

  for (auto* g : {&model.encoder, &model.erb_decoder, &model.df_decoder}) {
    modify(g->inputs.front(), "wrong_input", "graph input");
    modify(g->outputs.front(), "wrong_output", "graph output");
    std::swap(g->nodes[0], g->nodes[1]);
    reject("execution order");
    std::swap(g->nodes[0], g->nodes[1]);
    g->nodes.emplace_back();
    reject("node count");
    g->nodes.pop_back();
    g->initializers.emplace_back();
    reject("initializer count");
    g->initializers.pop_back();

    for (auto& t : g->initializers) {
      require(!t.values.empty() && !t.shape.empty(), "expected trained tensor");
      // A compatible checkpoint may have completely different learned values.
      t.values.front() += .25f;
      require(matches_hush_topology(model), "retrained coefficient rejected: " + t.name);
      ++weights;
      modify(t.name, t.name + "_other", "initializer identity");
      modify(t.shape.back(), t.shape.back() + 1, "initializer shape");
      t.values.push_back(0);
      reject("initializer storage length");
      t.values.pop_back();
    }

    for (auto& n : g->nodes) {
      if (n.op_type == "GRU") {
        std::swap(n.inputs[1], n.inputs[2]);  // W and R have identical dimensions.
        reject("GRU projections");
        std::swap(n.inputs[1], n.inputs[2]);
        modify(n.inputs[5], "", "initial hidden-state source");
        modify(n.outputs[1], "other_hidden", "final state name");
        modify(n.name, n.name + "_other", "state key");
      }
      if (n.op_type == "Relu") modify(n.op_type, "Tanh", "activation");
      if (n.op_type == "Add") modify(n.inputs.front(), "no_skip", "residual connection");
      if (n.op_type == "Conv") {
        n.attributes.emplace_back();
        reject("extra convolution attribute");
        n.attributes.pop_back();
      }
      for (auto& a : n.attributes) {
        if (!a.string.empty()) modify(a.string, a.string + "_other", a.name);
        if (!a.integers.empty()) modify(a.integers.front(), a.integers.front() + 1, a.name);
        if (!a.has_tensor) {
          modify(a.integer, a.integer + 1, a.name);
          continue;
        }
        modify(a.has_tensor, false, "tensor attribute presence");
        a.tensor.shape.push_back(1);
        reject("constant rank");
        a.tensor.shape.pop_back();
        if (!a.tensor.values.empty()) {
          modify(a.tensor.values.front(), a.tensor.values.front() == 0.f ? 1.f : 0.f, "constant value");
          ++constants;
        }
      }
    }
  }
  require(weights == 62 && constants > 0, "unexpected tensor coverage");
  require(matches_hush_topology(model), "retrained model must retain the compiled layout");
  std::cout << "PASS Hush topology: " << weights << " compatible weight changes, "
            << constants << " constants checked, " << rejected << " incompatible mutations rejected\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "usage: hush_topology_tests MODEL");
    auto model = runtime::HushModel::load(argv[1]);
    test(model);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
