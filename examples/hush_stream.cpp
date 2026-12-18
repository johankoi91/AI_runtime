// Two independent I/O timelines sharing one scheduler and checkpoint.
#include "runtime/hush_runtime.h"
#include <iostream>
#include <thread>

using namespace runtime::voiceflow;
using namespace std::chrono_literals;
int main(int argc,char** argv) {
  try {
    if(argc!=2) throw std::invalid_argument("usage: hush_stream MODEL.tar.gz");
    HushOptions config;
    config.max_batch_size=8;
    HushRuntime engine(argv[1],config);
    const auto start=Clock::now()+20ms;
    StreamOptions opts;
    opts.first_release=start;
    auto first=engine.openStream(opts);
    opts.first_release+=400us;
    auto second=engine.openStream(opts);
    auto feed=[](HushStream& stream,std::uint64_t offset,float sample){
      PCM pcm;
      pcm.fill(sample);
      auto status=stream.push({offset,pcm});
      while(status==Push::Busy){
        std::this_thread::yield();
        status=stream.push({offset,pcm});
      }
      if(status!=Push::Accepted)throw std::runtime_error("stream did not accept the frame");
    };
    for(unsigned i=0;i<8;++i) {
      std::this_thread::sleep_until(start+i*hop_period);
      feed(*first,i*hop,.03f);
      std::this_thread::sleep_until(start+i*hop_period+400us);
      feed(*second,i*hop,-.02f);
      for(auto* stream:{first.get(),second.get()}){
        Packet packet;
        while(stream->read(Clock::now(),packet)==Read::Ready){
          // Forward exactly packet.valid samples from packet.delivery.samples.
        }
      }
    }
    for(auto* stream:{first.get(),second.get()})stream->finish();
    for(auto* stream:{first.get(),second.get()}){
      Packet packet;
      for(;;){
        auto status=stream->read(Clock::now(),packet);
        if(status==Read::End)break;
        if(status==Read::Pending)std::this_thread::sleep_for(100us);
      }
      auto m=stream->metrics();
      if(m.delivered!=8)throw std::runtime_error("incomplete stream");
      std::cout<<"stream "<<stream->id()<<" enhanced="<<m.enhanced<<" missing="<<m.missing<<'\n';
    }
    return 0;
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
