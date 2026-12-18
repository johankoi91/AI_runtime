#include "runtime/onnx_plan.h"

#include <queue>
#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace runtime {

OnnxExecutionPlan OnnxExecutionPlan::compile(const OnnxGraph& graph) {
  OnnxExecutionPlan plan;
  plan.graph_outputs_ = graph.outputs;
  std::unordered_map<std::string, std::size_t> producer;
  for (std::size_t index = 0; index < graph.nodes.size(); ++index) {
    for (const std::string& output : graph.nodes[index].outputs) {
      if (!producer.emplace(output, index).second) throw std::invalid_argument("duplicate ONNX value producer: " + output);
    }
  }
  std::vector<std::vector<std::size_t>> outgoing(graph.nodes.size());
  std::vector<std::size_t> indegree(graph.nodes.size(), 0);
  plan.nodes_.resize(graph.nodes.size());
  for (std::size_t index = 0; index < graph.nodes.size(); ++index) {
    plan.nodes_[index].graph_index = index;
    for (const std::string& input : graph.nodes[index].inputs) {
      const auto found = producer.find(input);
      if (found == producer.end()) continue;
      plan.nodes_[index].dependencies.push_back(found->second);
      outgoing[found->second].push_back(index);
      ++indegree[index];
    }
  }
  std::queue<std::size_t> ready;
  for (std::size_t index = 0; index < indegree.size(); ++index) if (indegree[index] == 0) ready.push(index);
  std::vector<PlannedNode> ordered;
  while (!ready.empty()) {
    const std::size_t index = ready.front(); ready.pop();
    ordered.push_back(plan.nodes_[index]);
    for (std::size_t dependent : outgoing[index]) if (--indegree[dependent] == 0) ready.push(dependent);
  }
  if (ordered.size() != graph.nodes.size()) throw std::invalid_argument("ONNX graph contains a cycle");
  plan.nodes_ = std::move(ordered);

  // Count consumers once. Only produced intermediates enter the live set:
  // graph inputs and initializers cannot retire a slot they never acquired.
  std::unordered_map<std::string, std::size_t> remaining;
  for (const auto& node : graph.nodes)
    for (const auto& input : node.inputs)
      if (!input.empty()) ++remaining[input];
  plan.value_users_.assign(remaining.begin(),remaining.end());
  std::size_t live = 0;
  for (auto& planned : plan.nodes_) {
    const auto& node = graph.nodes[planned.graph_index];
    for (const auto& input : node.inputs) {
      if (input.empty()) continue;
      if (--remaining.at(input) == 0 && producer.contains(input) && !plan.is_graph_output(input))
        --live;
    }
    for (const auto& output : node.outputs) {
      if (output.empty()) continue;
      auto it = remaining.find(output);
      if (it != remaining.end()) planned.output_users += it->second;
      if (it != remaining.end() || plan.is_graph_output(output)) ++live;
    }
    plan.peak_live_values_ = std::max(plan.peak_live_values_, live);
  }
  return plan;
}

std::size_t OnnxExecutionPlan::output_users(const std::string& value_name) const {
  for (const auto& item : value_users_) if (item.first == value_name) return item.second;
  return 0;
}

bool OnnxExecutionPlan::is_graph_output(const std::string& value_name) const {
  return std::find(graph_outputs_.begin(), graph_outputs_.end(), value_name) != graph_outputs_.end();
}

}  // namespace runtime
