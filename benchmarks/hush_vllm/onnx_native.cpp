// Separate benchmark plugin. Only this dylib links the external SDK.
#include <onnxruntime_cxx_api.h>
#include <array>
#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
struct Graph {
  static Ort::SessionOptions options(){
    Ort::SessionOptions o;
    o.SetIntraOpNumThreads(1);o.SetInterOpNumThreads(1);
    o.SetExecutionMode(ORT_SEQUENTIAL);
    o.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    o.AddConfigEntry("session.intra_op.allow_spinning","0");
    o.AddConfigEntry("session.inter_op.allow_spinning","0");
    return o;
  }
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"hush-comparison"};
  Ort::Session session{env,"graph/hush-step.onnx",options()};
  Ort::MemoryInfo memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
  const char* in[9]={"feat_erb","feat_spec","state_erb_pad","state_spec_pad","state_enc_gru",
                     "state_erb_gru","state_df_gru0","state_df_gru1","state_df_gru2"};
  const char* out[9]={"m","coefs","next_erb_pad","next_spec_pad","next_enc_gru",
                      "next_erb_gru","next_df_gru0","next_df_gru1","next_df_gru2"};
  float x[1760]{}, y[2272]{};
  std::vector<Ort::Value> inputs,outputs;
  std::array<int,33> histogram{};
  Graph(){
    auto ni=session.GetInputNames(),no=session.GetOutputNames();
    if(!std::equal(ni.begin(),ni.end(),std::begin(in),std::end(in)) ||
       !std::equal(no.begin(),no.end(),std::begin(out),std::end(out)))
      throw std::invalid_argument("stateful Hush signature mismatch");
    for(int side=0;side<2;++side){
      auto& args=side?outputs:inputs;
      size_t cursor=0,limit=side?2272:1760;
      for(int i=0;i<9;++i){
        auto type=side?session.GetOutputTypeInfo(i):session.GetInputTypeInfo(i);
        auto info=type.GetTensorTypeAndShapeInfo();
        auto dims=info.GetShape();
        const auto count=info.GetElementCount();
        if(info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT||count>limit-cursor)
          throw std::invalid_argument("invalid shape or precision");
        args.push_back(Ort::Value::CreateTensor<float>(memory,(side?y:x)+cursor,count,dims.data(),dims.size()));
        cursor+=count;
      }
      if(cursor!=limit)throw std::invalid_argument("unexpected Hush row width");
    }
  }
  void step(int width,float* src,float* dst){
    for(int i=0;i<width;++i){
      std::copy_n(src+1760*i,1760,x);
      session.Run(Ort::RunOptions{nullptr},in,inputs.data(),9,out,outputs.data(),9);
      std::copy_n(y,2272,dst+2272*i);
    }
    ++histogram[width];
  }
};
std::unique_ptr<Graph> graph;
}
extern "C" int onnx_open(){
  try{
    if(std::string(OrtGetApiBase()->GetVersionString())!="1.23.2")return -1;
    graph=std::make_unique<Graph>();
    std::vector<float> x(32*1760),y(32*2272);
    for(int n:{1,8,32,8,1})graph->step(n,x.data(),y.data());
    graph->histogram.fill(0);
    return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return -1;}
}
extern "C" int onnx_apply(int n,float* x,float* y){
  if(!graph||n<1||n>32)return -1;
  try{graph->step(n,x,y);return 0;}
  catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return -1;}
}
extern "C" void onnx_close(int* histogram){
  std::copy_n(graph->histogram.data(),33,histogram);
  graph.reset();
}
