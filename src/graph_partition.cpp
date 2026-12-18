#include "runtime/graph_partition.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include "runtime/onnx_plan.h"

namespace runtime {
namespace {
using Id = std::size_t;
using Ids = std::vector<Id>;
using Names = std::vector<std::string>;

struct Rejected { std::string why; };
void need(bool value, const char* message) {
  if (!value) throw Rejected{message};
}
bool single(const OnnxNode& n) { return n.outputs.size()==1 && !n.outputs[0].empty(); }
void unique(Names& v,const std::string& x) {
  if (std::find(v.begin(),v.end(),x)==v.end()) v.push_back(x);
}

// Use explicit value edges. A valid producer can have a larger array index
// than its consumers; unused optional ONNX inputs have no edge.
struct Index {
  const OnnxGraph& graph;
  std::unordered_map<std::string,Id> producer;
  std::unordered_map<std::string,Ids> users;
  std::unordered_map<std::string,const WeightTensor*> weights;
  std::unordered_set<std::string> inputs,outputs;
  Ids order;

  explicit Index(const OnnxGraph& g):graph(g),inputs(g.inputs.begin(),g.inputs.end()),
      outputs(g.outputs.begin(),g.outputs.end()) {
    for(const auto& t:g.initializers)
      need(!t.name.empty() && weights.emplace(t.name,&t).second,"duplicate or empty initializer");
    for(Id i=0;i<g.nodes.size();++i){
      for(const auto& name:g.nodes[i].outputs)if(!name.empty())
        need(!inputs.contains(name) && !weights.contains(name) && producer.emplace(name,i).second,
             "multiple producers for one value");
      for(const auto& key:g.nodes[i].inputs)if(!key.empty())users[key].push_back(i);
    }
    for(const auto& [name,uses]:users)
      need(producer.contains(name)||inputs.contains(name)||weights.contains(name),"unbound tensor input");
    for(const auto& name:outputs)
      need(producer.contains(name)||inputs.contains(name)||weights.contains(name),"unbound graph output");
    auto plan=OnnxExecutionPlan::compile(graph);
    for(const auto& node:plan.nodes())order.push_back(node.graph_index);
  }

  const OnnxNode& node(Id i) const {return graph.nodes[i];}
  Id source(const std::string& name)const{
    auto it=producer.find(name);
    need(it!=producer.end(),"shape input is not produced locally");return it->second;
  }
  const Ids& consumers(const std::string& name)const{
    static const Ids empty;
    auto it=users.find(name);return it==users.end()?empty:it->second;
  }
  Id data_successor(const std::string& name)const{
    need(!outputs.contains(name),"intermediate is also a graph output");
    std::optional<Id> result;
    for(auto i:consumers(name)) {
      const auto& n=node(i);
      if(n.op_type=="Shape")continue;
      need(!result,"data fan-out at an internal value");
      need(!n.inputs.empty()&&n.inputs.front()==name,"incompatible data input position");
      result=i;
    }
    need(result.has_value(),"projection has no activation");return *result;
  }
  // Resolve a scalar-valued shape vector on a constant-only edge. Graph
  // inputs that overlap an initializer are overridable, not constants.
  void shape_constant(const std::string& name,int wanted,std::unordered_set<Id>& region)const{
    const WeightTensor* value=nullptr;
    if(auto it=weights.find(name);it!=weights.end() && !inputs.contains(name))value=it->second;
    else {
      Id id=source(name);
      const auto& c=node(id);
      need(c.op_type=="Constant"&&c.inputs.empty()&&single(c)&&c.attributes.size()==1&&
           c.attributes[0].name=="value"&&c.attributes[0].has_tensor,"shape argument must be constant");
      value=&c.attributes[0].tensor;
      region.insert(id);
    }
    need(value->shape==std::vector<Id>{1} && value->values.size()==1 &&
         value->values[0]==float(wanted),"incompatible shape constant");
  }
  // Prove Shape(value)[0:2] ++ [-1] = [B,T,H] for [B,T,1,H].
  // Other reshapes, data-dependent dimensions or shared helper outputs
  // are not safe to eliminate as part of this projection.
  void flatten(Id id,const std::string& value,std::unordered_set<Id>& region)const{
    const auto& reshape=node(id);
    need(reshape.inputs.size()==2 && single(reshape) &&
         (reshape.attributes.empty()||(reshape.attributes.size()==1&&
          reshape.attributes[0].name=="allowzero"&&reshape.attributes[0].integer==0)),
         "unsupported Reshape attributes");
    const Id cat_id=source(reshape.inputs[1]);const auto& cat=node(cat_id);
    need(cat.op_type=="Concat"&&single(cat)&&cat.inputs.size()==2&&cat.attributes.size()==1&&
         cat.attributes.front().name=="axis"&&cat.attributes.front().integer==0,"expected axis-zero shape Concat");
    Id slice_id=source(cat.inputs[0]);const auto& slice=node(slice_id);
    need(slice.op_type=="Slice"&&single(slice)&&slice.attributes.empty()&&
         (slice.inputs.size()==4||slice.inputs.size()==5),"expected shape prefix Slice");
    Id shape_id=source(slice.inputs[0]);const auto& shape=node(shape_id);
    need(shape.op_type=="Shape"&&single(shape)&&shape.inputs==Names{value}&&shape.attributes.empty(),
         "shape must be derived from this projection");
    region.insert({id,cat_id,slice_id,shape_id});
    shape_constant(slice.inputs[1],0,region);
    shape_constant(slice.inputs[2],2,region);
    shape_constant(slice.inputs[3],0,region);
    if(slice.inputs.size()==5&&!slice.inputs[4].empty()) shape_constant(slice.inputs[4],1,region);
    shape_constant(cat.inputs[1],-1,region);
  }

  GraphPartition match(Id start,Id in,Id out,bool hush)const{
    const auto& proj=node(start);
    const bool grouped=proj.op_type=="Einsum";
    need(single(proj)&&proj.inputs.size()==2&&!proj.inputs[0].empty(),"invalid projection arity");
    if(grouped){
      need(proj.attributes.size()==1 && proj.attributes[0].name=="equation" &&
           proj.attributes[0].string=="btgi,gih->btgh","incompatible Einsum equation");
    }else need(proj.op_type=="MatMul"&&proj.attributes.empty(),"unsupported projection operator");
    const auto& weight=proj.inputs[1];
    auto it=weights.find(weight);
    need(it!=weights.end()&&!inputs.contains(weight),"projection weight is not fixed");
    const auto& w=*it->second;
    const auto shape=grouped?std::vector<Id>{1,in,out}:std::vector<Id>{in,out};
    need(w.shape==shape&&w.values.size()==in*out,"projection shape or storage mismatch");
    need(std::all_of(w.values.begin(),w.values.end(),[](float f){return std::isfinite(f);}),
         "non-finite projection weight");
    std::unordered_set<Id> region{start};
    Id next=data_successor(proj.outputs[0]),view=graph.nodes.size();
    if(node(next).op_type=="Reshape"){
      need(grouped,"cannot infer a MatMul reshape without a rank contract");
      view=next;
      flatten(view,proj.outputs[0],region);
      next=data_successor(node(view).outputs[0]);
    }
    const auto& act=node(next);
    need(act.op_type=="Tanh"||(!hush&&(act.op_type=="Relu"||act.op_type=="Sigmoid")),
         "no supported stateless activation at projection boundary");
    need(single(act)&&act.inputs.size()==1&&act.attributes.empty(),"incompatible activation");
    need(outputs.contains(act.outputs[0])||!consumers(act.outputs[0]).empty(),"unused activation output");
    region.insert(next);
    GraphPartition p;
    for(auto i:order)if(region.contains(i)){
      const auto& n=node(i);
      p.nodes.push_back(i);
      if(i!=start&&i!=next&&i!=view)p.shape_nodes.push_back(i);
      for(const auto& x:n.inputs)if(!x.empty()){
        if(weights.contains(x))unique(p.initializers,x);
        else if(!producer.contains(x)||!region.contains(producer.at(x)))unique(p.inputs,x);
      }
      for(const auto& y:n.outputs){
        bool external=outputs.contains(y);
        for(auto user:consumers(y))external |= !region.contains(user);
        if(external){
          need(i==next,"shape branch or intermediate escapes partition");
          unique(p.outputs,y);
        }
      }
    }
    need(p.inputs==Names{proj.inputs[0]}&&p.outputs==Names{act.outputs[0]},
         "unexpected external input or output");
    // Independent constants may be serialized before the projection. Place
    // the root first without disturbing dependencies among the helpers.
    auto root=std::find(p.nodes.begin(),p.nodes.end(),start);
    std::rotate(p.nodes.begin(),root,root+1);
    p.reason=proj.op_type+" -> "+(view==graph.nodes.size()?"":"Reshape -> ")+act.op_type+
             " with a single data edge and compatible dimensions";
    return p;
  }
};

std::vector<GraphPartition> find(const OnnxGraph& graph,Id in,Id out,bool hush,std::string* why) {
  if(why)*why="no compatible projection";
  try {
    need(in && out && in<=std::numeric_limits<Id>::max()/out,"invalid projection dimensions");
    Index index(graph);
    std::vector<GraphPartition> result;
    for(auto id:index.order){
      const auto& n=index.node(id);
      if(n.op_type!="MatMul"&&n.op_type!="Einsum")continue;
      try{result.push_back(index.match(id,in,out,hush));}
      catch(const Rejected& e){if(why)*why=e.why;}
    }
    if(!result.empty()&&why)why->clear();
    return result;
  }catch(const Rejected& e){if(why)*why=e.why;}
   catch(const std::invalid_argument& e){if(why)*why=e.what();}
  return {};
}
} // namespace

std::vector<GraphPartition> find_projection_partitions(const OnnxGraph& g,std::size_t in,
                                                       std::size_t out,std::string* reason){
  return find(g,in,out,false,reason);
}
std::optional<GraphPartition> find_hush_df_projection(const OnnxGraph& g,std::string* reason){
  auto candidates=find(g,256,640,true,reason);
  if(candidates.size()!=1){
    if(candidates.size()>1&&reason)*reason="ambiguous DF projection";
    return std::nullopt;
  }
  return candidates.front();
}
} // namespace runtime
