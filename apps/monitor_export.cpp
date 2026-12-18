// Export the verified Hush weights as little-endian Float32 for a local,
// self-contained browser demo. No third-party inference engine is needed.
#include "runtime/hush_plan.h"
#include "runtime/hush_session.h"
#include "runtime/detail/hush_topology.h"
#include "runtime/audio.h"
#include <bit>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace runtime;
namespace fs = std::filesystem;
int main(int argc, char** argv) {
  try {
    if (argc!=5 || std::endian::native!=std::endian::little)
      throw std::invalid_argument("usage: monitor_export MODEL A.wav B.wav NEW_DIR (little-endian)");
    const auto m=HushModel::load(argv[1]);
    if (!matches_hush_topology(m)) throw std::runtime_error("Hush graph mismatch");
    fs::path dir(argv[4]);
    if (!fs::create_directory(dir))throw std::runtime_error("select a new output directory");
    std::ofstream data(dir/"graph.bin",std::ios::binary), index(dir/"graph.json");
    data.exceptions(std::ios::failbit|std::ios::badbit);index.exceptions(std::ios::failbit|std::ios::badbit);
    index<<"{";
    auto export_graph=[&](const OnnxGraph& g,std::string prefix) {
      for (const auto& w:g.initializers) {
        const auto offset=static_cast<std::size_t>(data.tellp())/sizeof(float);
        for(std::size_t n=0;n<g.nodes.size();++n) {
          const auto& inputs=g.nodes[n].inputs;
          for(std::size_t k=0;k<inputs.size();++k) if(inputs[k]==w.name){
            if(index.tellp()>1)index<<",";
            index<<"\""<<prefix<<"."<<n<<"."<<k<<"\":["<<offset<<","<<w.values.size()<<"]";
          }
        }
        data.write(reinterpret_cast<const char*>(w.values.data()),w.values.size()*sizeof(float));
      }
    };
    export_graph(m.encoder,"enc");export_graph(m.erb_decoder,"erb");export_graph(m.df_decoder,"df");
    index<<"}\n";index.close();data.close();
    // The references are separate from the web payload. They are never
    // embedded as playback tracks or used by the live engine.
    auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
    PlannedCPU cpu;
    for(int test=0;test<3;++test) {
      HushStreamSession session(m,cpu);MemoryPool pool;
      std::ofstream testData(dir/("test-"+std::to_string(test)+".bin"),std::ios::binary);
      testData.exceptions(std::ios::failbit|std::ios::badbit);
      for(int frame=0;frame<1100;++frame) {
        std::vector<float> x(160);
        for(int j=0;j<160;++j){
          auto i=frame*160+j;
          x[j]=test==0?a[i%a.size()]:test==1?b[i%b.size()]:
            .45f*(a[i%a.size()]+(frame%500<250?.1f:1.f)*b[(i+8831)%b.size()]);
        }
        pool.reset();
        auto out=session.process_audio(AudioFrame::mono_16k(x),"feat_erb","feat_spec","m",cpu,pool);
        testData.write(reinterpret_cast<const char*>(x.data()),160*sizeof(float));
        testData.write(reinterpret_cast<const char*>(out.samples().data()),160*sizeof(float));
      }
    }
  } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
