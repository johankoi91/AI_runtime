// The reference is used to construct test mixtures and measure outputs only.
// Neither the original speaker nor its level is supplied to SpeechGuard.
#include "runtime/voiceflow.h"
#include "runtime/cpu_backend.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace runtime;
using namespace runtime::voiceflow;
using Audio = std::vector<float>;

namespace {
double energy(const Audio& x) {
  double sum = 0;
  for (auto v : x) sum += double(v) * v;
  return sum;
}
double score(const Audio& reference, const Audio& test) {
  const double a = std::accumulate(reference.begin(),reference.end(),0.)/reference.size();
  const double b = std::accumulate(test.begin(),test.end(),0.)/test.size();
  double rr=0, tt=0, rt=0;
  for(std::size_t i=0;i<test.size();++i) {
    const double r=reference[i]-a, t=test[i]-b;
    rr+=r*r; tt+=t*t; rt+=r*t;
  }
  const auto projected=rt*rt/std::max(1e-15,rr);
  return 10*std::log10(std::max(1e-15,projected)/std::max(1e-15,tt-projected));
}
void check(bool ok,const char* message) {
  if (!ok) throw std::runtime_error(message);
}
}  // namespace

int main(int argc,char** argv) {
  try {
    if (argc!=4) throw std::runtime_error("usage: voiceflow_quality MODEL A.wav B.wav");
    auto model=HushModel::load(argv[1]);
    const Audio a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
    check(energy(a)>1e-8 && energy(b)>1e-8,"invalid clean material");
    CPUBackend cpu;
    MemoryPool pool;
    Hush original(model,cpu), protected_node(model,cpu,true);
    std::cout << "{\"source\":\"two synthetic recordings, roles exchanged, no clean input to guard\",\"cases\":[";
    bool first=true;
    for (int speaker : {0,1}) {
      const auto& clean=speaker?b:a;
      const auto& other=speaker?a:b;
      for (int db : {100,24,18,12,0}) {
        Audio mix(clean.size()), wet, limited;
        const auto offset=speaker?std::size_t{10073}:0;
        const double ratio=db==100?0:std::sqrt(energy(clean)/clean.size()/(energy(other)/other.size()))*
                                           std::pow(10.,-db/20.);
        for (std::size_t i=0;i<mix.size();++i)
          mix[i]=clean[i]+ratio*other[(i+offset)%other.size()];
        original.reset();
        protected_node.reset();
        for(std::size_t pos=0;pos<((mix.size()+hop-1)/hop+1)*hop;pos+=hop) {
          PCM x{},y{};
          if(pos<mix.size()) {
            std::copy_n(mix.begin()+pos,std::min(hop,mix.size()-pos),x.begin());
            y=x;
            pool.reset();
            original.process(x,cpu,pool);
            pool.reset();
            protected_node.process(y,cpu,pool);
          } else {
            pool.reset();
            check(original.finish(x,cpu,pool),"missing raw tail");
            pool.reset();
            check(protected_node.finish(y,cpu,pool),"missing guard tail");
          }
          if (pos>0) {
            const auto valid=std::min(hop,mix.size()-(pos-hop));
            wet.insert(wet.end(),x.begin(),x.begin()+valid);
            limited.insert(limited.end(),y.begin(),y.begin()+valid);
          }
        }
        check(wet.size()==clean.size() && limited.size()==clean.size(),"wrong length");
        const auto raw=score(clean,wet),guarded=score(clean,limited);
        check(std::isfinite(guarded) && std::isfinite(raw),"invalid SI-SDR");
        if(!first) std::cout << ',';
        first=false;
        std::cout << "{\"main\":\"" << (speaker?"B":"A") << "\",\"background_db\":"
                  << (db==100?"null":std::to_string(-db)) << ",\"input_db\":"
                  << (db==100?"null":std::to_string(score(clean,mix))) << ",\"model_db\":" << raw
                  << ",\"guard_db\":" << guarded << ",\"samples\":" << clean.size() << "}" << std::flush;
      }
    }
    std::cout << "]}\n";
    return 0;
  } catch(const std::exception& e) {
    std::cerr << "quality sweep: " << e.what() << '\n';
    return 1;
  }
}
