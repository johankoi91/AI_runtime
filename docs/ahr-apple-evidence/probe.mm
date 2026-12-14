#import <Foundation/Foundation.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include "runtime/audio.h"
#include "runtime/cpu_backend.h"
#include "runtime/hush_model.h"
#include "runtime/hush_session.h"
#include "runtime/metal_backend.h"

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      if (argc != 5) throw std::runtime_error("probe cpu|metal bundle input.wav times.txt");
      const bool metal = std::string(argv[1]) == "metal";
      const auto model = runtime::HushModel::load(argv[2]);
      const auto pcm = runtime::read_wav_mono16(argv[3]);
      if (pcm.empty()) throw std::runtime_error("empty input");
      std::unique_ptr<runtime::Backend> backend;
      if (metal) backend = std::make_unique<runtime::MetalBackend>();
      else backend = std::make_unique<runtime::CPUBackend>();
      runtime::HushStreamSession session(model, *backend);
      runtime::MemoryPool pool;
      std::vector<double> times;
      constexpr int warmup=64, n=1000;
      times.reserve(n);
      double sum2=0;
      for (int i=0;i<warmup+n;++i) {
        @autoreleasepool {
          std::vector<float> samples(160);
          for (int j=0;j<160;++j) samples[j]=pcm[(i*160+j)%pcm.size()];
          auto input=runtime::AudioFrame::mono_16k(std::move(samples));
          auto start=std::chrono::steady_clock::now();
          auto output=session.process_audio(input,"feat_erb","feat_spec","m",*backend,pool);
          auto stop=std::chrono::steady_clock::now();
          if (i>=warmup) times.push_back(std::chrono::duration<double,std::milli>(stop-start).count());
          if (output.sample_count()!=160) throw std::runtime_error("bad output count");
          for (float s:output.samples()) {
            if (!std::isfinite(s)) throw std::runtime_error("bad output");
            sum2+=double(s)*s;
          }
          pool.reset();
        }
      }
      std::ofstream raw(argv[4]);
      for (double t:times) raw<<t<<'\n';
      raw.close();
      std::sort(times.begin(),times.end());
      std::cout<<"backend="<<backend->name()<<" input_samples="<<pcm.size()<<" warmup="<<warmup<<" n="<<n
      <<" median_ms="<<(times[n/2-1]+times[n/2])/2<<" p99_ms="<<times[n*99/100-1]
      <<" max_ms="<<times.back()<<" over_10ms="<<std::count_if(times.begin(),times.end(),[](double x){return x>10.;})
      <<" sum_squared="<<sum2<<std::endl;
      return 0;
    } catch (const std::exception& exc) {
      std::cerr<<"probe: "<<exc.what()<<std::endl;
      return 1;
    }
  }
}
