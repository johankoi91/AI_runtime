// Reuse the real C++ pacer, release ledger, deadlines, reference and scoring.
#include "comparison_graph.h"
#include "../hush_system/continuous.mm"

extern "C" int vf_continuous(const char* bundle,const char* a,const char* b,int ms,
                             const char* engine,const char* output,ComparisonGraph::Callback callback,int streams){
  @autoreleasepool{
    try{
      const std::string_view name=engine;
      const bool external=name=="onnxruntime"||name=="vllm";
      check((external||name=="voiceflow"||name=="voiceflow_cpu") && external==bool(callback),
            "unexpected engine or callback");
      check(streams==0||streams==1||streams==8||streams==32||streams==64,"invalid streams");
      check(ms>=500&&ms<=(streams?40000:5000)&&ms%10==0,"invalid duration");
      ComparisonGraph::install=callback;
      auto data=trial(bundle,read_wav_mono16(a),read_wav_mono16(b),ms,name!="voiceflow",streams);
      ComparisonGraph::install=nullptr;
      auto* bytes=[NSJSONSerialization dataWithJSONObject:data options:NSJSONWritingSortedKeys error:nullptr];
      check(bytes&&[bytes writeToFile:@(output) atomically:YES],"cannot write result");
      return 0;
    }catch(const std::exception& e){
      ComparisonGraph::install=nullptr;
      std::cerr<<e.what()<<std::endl;
      return 1;
    }
  }
}
