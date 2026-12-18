#include "runtime/graph_partition.h"
#include "runtime/hush_model.h"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
using namespace runtime;
void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
OnnxNode node(std::string op,std::vector<std::string> inputs,std::string output){
  return OnnxNode{"irrelevant",std::move(op),std::move(inputs),{std::move(output)},{}};
}
OnnxNode constant(std::string result,float value){
  auto c=node("Constant",{},std::move(result));
  OnnxNode::Attribute a;a.name="value";a.has_tensor=true;a.tensor.shape={1};a.tensor.values={value};
  c.attributes.push_back(std::move(a));return c;
}
OnnxGraph grouped(){
  OnnxGraph g;
  g.inputs={"x"};g.outputs={"y"};
  g.initializers.push_back({"weight",{1,2,3},{1,2,3,4,5,6}});
  g.nodes={node("Einsum",{"x","weight"},"z"),node("Shape",{"z"},"shape"),
      constant("axis",0),constant("start",0),constant("end",2),
      node("Slice",{"shape","start","end","axis"},"prefix"),constant("infer",-1),
      node("Concat",{"prefix","infer"},"dims"),node("Reshape",{"z","dims"},"flat"),
      node("Tanh",{"flat"},"y")};
  OnnxNode::Attribute equation;equation.name="equation";equation.string="btgi,gih->btgh";
  g.nodes[0].attributes.push_back(equation);
  OnnxNode::Attribute axis;axis.name="axis";axis.integer=0;g.nodes[7].attributes.push_back(axis);
  return g;
}
void reject(OnnxGraph g,const char* why){
  std::string reason;
  check(find_projection_partitions(g,2,3,&reason).empty()&&!reason.empty(),why);
}
void synthetic(){
  auto g=grouped();
  auto parts=find_projection_partitions(g,2,3);
  check(parts.size()==1&&parts[0].nodes.size()==10&&parts[0].shape_nodes.size()==7,"shape closure");
  std::reverse(g.nodes.begin(),g.nodes.end());
  parts=find_projection_partitions(g,2,3);
  check(parts.size()==1&&parts[0].nodes.front()==9&&parts[0].nodes.back()==0,"topological order");
  check(parts[0].inputs==g.inputs&&parts[0].outputs==g.outputs&&
          parts[0].initializers==std::vector<std::string>{"weight"},"wrong boundaries");
  auto a=grouped();a.nodes.push_back(node("Identity",{"z"},"leak"));reject(a,"internal branch");
  a=grouped();a.outputs.push_back("z");reject(a,"intermediate graph output");
  a=grouped();a.nodes.push_back(node("Identity",{"shape"},"side"));reject(a,"shape leak");
  a=grouped();a.nodes[7].attributes[0].integer=1;reject(a,"shape axis");
  a=grouped();a.nodes[4].attributes[0].tensor.values[0]=1;reject(a,"lost time dimension");
  a=grouped();a.nodes[6].attributes[0].tensor.values[0]=0;reject(a,"no inferred width");
  a=grouped();a.nodes[1].inputs[0]="x";reject(a,"shape provenance");
  a=grouped();a.nodes[0].attributes[0].string="btgi,gih->bthg";reject(a,"layout change");
  a=grouped();a.nodes[9].op_type="GRU";reject(a,"stateful operation");
  a=grouped();a.initializers[0].shape={2,1,3};reject(a,"weight transposition");
  a=grouped();a.initializers[0].values.pop_back();reject(a,"short weights");
  a=grouped();a.initializers[0].values[2]=std::numeric_limits<float>::infinity();reject(a,"infinite weight");
  a=grouped();a.inputs.push_back("weight");reject(a,"overridable weight");
  a=grouped();a.nodes[0].inputs[0]="missing";reject(a,"dangling input");
  a=grouped();a.nodes[0].inputs[0]="y";reject(a,"cycle");
  a=grouped();a.nodes.push_back(node("Relu",{"x"},"z"));reject(a,"duplicate producer");
  check(find_projection_partitions(g,0,3).empty(),"zero width");
  check(find_projection_partitions(g,std::numeric_limits<size_t>::max(),3).empty(),"shape overflow");
  OnnxGraph dense;
  dense.inputs={"x"};dense.outputs={"y","v"};
  dense.initializers={{"weights",{2,3},{1,2,3,4,5,6}}};
  dense.nodes={node("MatMul",{"x","weights"},"d"),node("Relu",{"d"},"y"),
      node("MatMul",{"x","weights"},"e"),node("Sigmoid",{"e"},"v")};
  check(find_projection_partitions(dense,2,3).size()==2,"multiple independent regions");
  dense.nodes[1].op_type="LSTM";
  check(find_projection_partitions(dense,2,3).size()==1,"state boundary");
}
void real(const char* model){
  auto m=HushModel::load(model);
  auto& g=m.df_decoder;
  std::string why;
  auto p=find_hush_df_projection(g,&why);
  if(!p)throw std::runtime_error("DF partition not found: "+why);
  check(p->nodes.front()==73&&p->nodes.back()==82&&p->nodes.size()==10,"wrong DF boundary");
  check(p->inputs==std::vector<std::string>{g.nodes[73].inputs[0]}&&p->outputs==g.nodes[82].outputs&&
        p->initializers==std::vector<std::string>{g.nodes[73].inputs[1]},"wrong DF values");
  for(auto& n:g.nodes)n.name.clear();
  std::reverse(g.nodes.begin(),g.nodes.end());
  auto renamed=find_hush_df_projection(g,&why);
  check(renamed&&renamed->inputs==p->inputs&&renamed->outputs==p->outputs,"names or indices hard-coded");
  g.nodes[renamed->nodes.back()].op_type="Relu";
  check(!find_hush_df_projection(g,&why)&&!why.empty(),"activation mismatch");
  std::cout<<"DF projection: "<<p->inputs[0]<<" -> "<<p->outputs[0]<<" ("<<p->nodes.size()<<" nodes)\n";
}
} // namespace
int main(int argc,char** argv){
  try{
    synthetic();
    if(argc>1)real(argv[1]);
    std::cout<<"PASS graph partitions, shape dependencies and state boundaries\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
