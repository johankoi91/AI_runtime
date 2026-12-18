#include "runtime/hush_df_metal.h"
#include "runtime/hush_plan.h"
#include "hush_history.h"
#include "runtime/projection_router.h"
#include "runtime/graph_partition.h"
#include "runtime/hush_device_projection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include "runtime/detail/hush_ops.h"
#include "runtime/detail/hush_topology.h"
#include "runtime/onnx_executor.h"
#ifdef VOICEFLOW_ANE_STUDY
#include "bridge.h"
#endif

namespace runtime {
namespace {
using namespace hush_ops;
struct Layer {
  const float* w;
  const float* bias;
  const float* recurrent;

  Layer(const OnnxGraph& graph, std::size_t index) {
    const auto& node = graph.nodes.at(index);
    auto bind = [&](std::size_t slot) {
      return graph.initializer(node.inputs.at(slot)).values.data();
    };
    const bool gru = node.op_type == "GRU";
    w = bind(1);
    recurrent = gru ? bind(2) : nullptr;
    bias = node.inputs.size()>2 ? bind(gru ? 3 : 2) : nullptr;
  }
  void step(const float* x, const float* state, float* y) const {
    accelerated_gru_step(x,state,w,recurrent,bias,y);
  }
};

struct SepConv {
  Layer depth, point;
  SepConv(const OnnxGraph& g, std::size_t i) : depth(g,i),point(g,i+1) {}
  void apply(const float* input,float* scratch,float* output,int width,int stride,
             bool up=false) const {
    depthwise(input,depth.w,scratch,width,stride,up);
    pointwise(scratch,point.w,point.bias,output,up ? width*stride : width/stride,16);
  }
};

// NCHW for the convolution paths, frequency-major for the dense paths.
// Transpose is a view for dimensions of one; only these nontrivial shuffles remain.
template<int Width,int Channels>
void swap_axes(const float* src, float* dst) {
  for (int i=0;i<Channels;++i)
    for (int j=0;j<Width;++j) dst[j*Channels+i]=src[i*Width+j];
}

struct alignas(64) Workspace {
  // e0..e3 and c0 survive until the two decoders have consumed their skips.
  float e0[512],e1[256],e2[128],e3[128],c0[1024];
  float a[1024],b[640],emb[128];
  float erb_window[96],spec_window[384];
  float state[2][5][256];
  unsigned current;
};

void advance(float* window, const float* input, int width) {
  std::copy_n(window+width,2*width,window);
  std::copy_n(input,width,window+2*width);
}
}  // namespace

struct HushBindings {
  const HushModel& model;
  // Node positions are bound only after verifying all graph edges, constants,
  // attributes and weight shapes. No name lookup occurs in the step loop.
  Layer first, spec, mix, df_emb, enc_in, enc_out, erb_in, erb_out;
  Layer df_in, df_skip, df_out, final;
  std::array<Layer,5> cells;
  std::array<Layer,4> skips;
  std::array<SepConv,3> down, up;
  SepConv spec_down;
  explicit HushBindings(const HushModel& m)
      : model(m),first(m.encoder,17),spec(m.encoder,45),mix(m.encoder,46),
        df_emb(m.encoder,74),enc_in(m.encoder,108),enc_out(m.encoder,146),
        erb_in(m.erb_decoder,23),erb_out(m.erb_decoder,61),df_in(m.df_decoder,14),
        df_skip(m.df_decoder,56),df_out(m.df_decoder,find_hush_df_projection(m.df_decoder).value().nodes.front()),final(m.erb_decoder,102),
        cells{{{m.encoder,128},{m.erb_decoder,43},{m.df_decoder,38},
               {m.df_decoder,45},{m.df_decoder,52}}},
        skips{{{m.erb_decoder,81},{m.erb_decoder,87},{m.erb_decoder,93},{m.erb_decoder,99}}},
        down{{{m.encoder,19},{m.encoder,22},{m.encoder,25}}},
        up{{{m.erb_decoder,84},{m.erb_decoder,90},{m.erb_decoder,96}}},
        spec_down(m.encoder,48) {}

};

// Reuse only immutable pointers into an already checked model. Each stream
// gets empty history, scratch, projection cursor and optional shared buffers.
struct HushPlan::Impl : HushBindings {
  explicit Impl(const HushModel& m) : HushBindings(m) {}
  explicit Impl(const HushBindings& bindings) : HushBindings(bindings) {}
  Workspace ws{};
  ProjectionCursor cursor;
  std::unique_ptr<SharedProjectionInput> shared[2];
  float* df_state(unsigned slot) {
    return shared[slot]?shared[slot]->data():ws.state[slot][4];
  }

  std::shared_ptr<HushHistory> row;
  ~Impl(){ release_row(); }
  void release_row(){
    if(row)row->in_use.clear(std::memory_order_release);
    row.reset();
    conv_resident=filter_resident=false;
  }
  unsigned bank=0;
  bool conv_resident=false,filter_resident=false;
  void sync_filter(std::vector<float>& history) {
    if(row && filter_resident){
      auto* p=row->at(bank)+1600;
      history.assign(p,p+512);filter_resident=false;
    }
  }
  void restore() {
    if(!row)return;
    auto* old=row->at(bank);
    for(int i=0;i<5;++i)std::copy_n(old+256*i,256,i==4?df_state(ws.current):ws.state[ws.current][i]);
    if(conv_resident){
      std::copy_n(old+1280,64,ws.erb_window+32);
      for(int i=0;i<2;++i)std::copy_n(old+1344+128*i,128,ws.spec_window+64+192*i);
    }
    release_row();
  }
  void advance_windows(const float* erb,const float* df) {
    auto& s=ws;
    advance(s.erb_window,erb,32);
    for (int i=0;i<2;++i) advance(s.spec_window+i*192,df+64*i,64);

  }
  void encode_features(const float* erb,const float* df) {
    auto& s=ws;
    advance_windows(erb,df);
    causal(s.erb_window,first.w,first.bias,s.e0,1,32);
    down[0].apply(s.e0,s.a,s.e1,32,2);
    down[1].apply(s.e1,s.a,s.e2,16,2);
    down[2].apply(s.e2,s.a,s.e3,8,1);
    causal(s.spec_window,spec.w,nullptr,s.a,2,64);
    pointwise(s.a,mix.w,mix.bias,s.c0,64,16);
    spec_down.apply(s.c0,s.b,s.a,64,2);
    finish_features();
  }
  void finish_features() {
    auto& s=ws;
    swap_axes<32,16>(s.a,s.b);
    project(s.b,df_emb.w,s.a,16,32,8,true);
    swap_axes<8,16>(s.e3,s.b);
    for(int i=0;i<128;++i) s.a[i]+=s.b[i];
  }
  void encode_recurrent() {
    auto& s=ws;
    auto& old=s.state[s.current];
    auto& next=s.state[1-s.current];
    project(s.a,enc_in.w,s.b,1,128,256,true);
    cells[0].step(s.b,old[0],next[0]);
    project(next[0],enc_out.w,s.emb,1,256,128,true);
  }

  void erb_branch(float* gains) {
    auto& s=ws;
    auto& old=s.state[s.current];
    auto& next=s.state[1-s.current];
    // The audio API consumes m and coefs only. lsnr has no outgoing state.
    project(s.emb,erb_in.w,s.a,1,128,256,true);
    cells[1].step(s.a,old[1],next[1]);
    if (!gains) return;
    project(next[1],erb_out.w,s.a,1,256,128,true);
    erb_output(s.a,gains);
  }
  void erb_output(const float* projection,float* gains) {
    auto& s=ws;
    swap_axes<16,8>(projection,s.b);
    const float* skip[]={s.e3,s.e2,s.e1,s.e0};
    constexpr int widths[]={8,8,16,32};
    for (int i=0;i<4;++i) {
      pointwise(skip[i],skips[i].w,skips[i].bias,s.b,widths[i],16,s.b);
      if (i<3) up[i].apply(s.b,s.a,s.b,widths[i],i ? 2 : 1,i!=0);
    }
    mask(s.b,final.w,final.bias[0],gains);

  }

  void df_cpu() {
    auto& s=ws;
    auto& old=s.state[s.current];
    auto& next=s.state[1-s.current];
    project(s.emb,df_in.w,s.a,8,16,32,true);
    cells[2].step(s.a,old[2],next[2]);
    cells[3].step(next[2],old[3],next[3]);
    cells[4].step(next[3],df_state(s.current),df_state(1-s.current));
  }

  void finish_cpu(float* coefs,ProjectionRouter* router) {
    auto& s=ws;
    if (router) {
      router->execute(df_state(1-s.current),df_out.w,s.a,s.b,coefs,cursor,shared[1-s.current].get());
    } else {
      project(df_state(1-s.current),df_out.w,s.a,1,256,640,false);
      for (int bin=0;bin<64;++bin)
        for (int j=0;j<10;++j)
          coefs[bin*10+j]=std::tanh(s.a[bin*10+j])+s.b[j*64+bin];
    }
  }

  void run(const float* erb,const float* df,float* gains,float* coefs,ProjectionRouter* router=nullptr) {
    restore();
    encode_features(erb,df);
    encode_recurrent();
    erb_branch(gains);
    df_cpu();
    if (gains) {
      pointwise(ws.c0,df_skip.w,df_skip.bias,ws.b,64,10);
      finish_cpu(coefs,router);
    }
    ws.current=1-ws.current;
  }
};

void HushPlan::sync_filter(std::vector<float>& history){impl_->sync_filter(history);}

bool HushPlan::run_resident(std::span<const Lane> lanes,HushDFMetal& device,HushGPUPlan plan){
  const auto n=lanes.size();
  const unsigned level=device.residency();
  const bool enc=level==2||level==4,dec=level>=3;
  std::array<float*,128> data{};
  // Reserve before advancing any history. Only the command owner assigns rows.
  for(const auto& l:lanes){
    auto& p=*l.plan->impl_;
    if(p.row && !device.owns(*p.row)){
      if(l.history)p.sync_filter(*l.history);
      p.restore();
    }
    if(!p.row){
      p.row=device.acquire();
      if(!p.row){
        for(const auto& a:lanes){
          if(a.history)a.plan->sync_filter(*a.history);
          a.plan->run(a.erb,a.spec,a.mask,a.coefs);
        }
        return false;
      }
      p.bank=0;
      auto* old=p.row->at(0);
      auto& s=p.ws;
      for(int k=0;k<5;++k)std::copy_n(k==4?p.df_state(s.current):s.state[s.current][k],256,old+256*k);
      p.conv_resident=enc;
      if(enc){
        std::copy_n(s.erb_window+32,64,old+1280);
        for(int i=0;i<2;++i)std::copy_n(s.spec_window+64+192*i,128,old+1344+128*i);
      }
      if(dec){
        if(l.history && l.history->size()==512)std::copy_n(l.history->data(),512,old+1600);
        else std::fill_n(old+1600,512,0.f);
      }
    }
  }
  for(size_t i=0;i<n;++i){
    const auto& l=lanes[i];auto& p=*l.plan->impl_;auto& s=p.ws;
    auto* a=data[i]=device.stage(i,*p.row,p.bank);
    if(enc){
      std::copy_n(l.erb,32,a+3844);std::copy_n(l.spec,128,a+3876);
    }else{
      p.encode_features(l.erb,l.spec);
      std::copy_n(s.a,128,device.encoded()+128*i);
      if(dec){
        std::copy_n(s.e0,512,a+480);std::copy_n(s.e1,256,a+992);
        std::copy_n(s.e2,128,a+1248);std::copy_n(s.e3,128,a+1376);std::copy_n(s.c0,1024,a+1504);
      }
    }
    if(dec){
      if(l.spectrum)std::copy_n(l.spectrum,322,a+3200);
      else std::fill_n(a+3200,322,0.f);
    }
  }
  bool used=false;
  try{
    device.submit_resident(n,plan);
    if(!enc&&!dec)for(const auto& l:lanes){
      auto& p=*l.plan->impl_;
      pointwise(p.ws.c0,p.df_skip.w,p.df_skip.bias,p.ws.b,64,10);
      swap_axes<64,10>(p.ws.b,l.coefs);
    }
    device.wait();
    used=device.valid_resident(n);
  }catch(const std::exception&){used=false;}
  if(!used){
    if(plan!=HushGPUPlan::Shader && device.healthy())device.quarantine_tensor();
    else device.quarantine();
  }
  for(size_t i=0;i<n;++i){
    const auto& l=lanes[i];auto& p=*l.plan->impl_;auto& s=p.ws;
    const auto* a=data[i];
    if(!used){
      if(l.history)p.sync_filter(*l.history);
      p.restore();
      // CPU encoder has advanced its own windows. GPU encoder has written
      // only the inactive bank; replay the hop from the committed windows.
      if(enc)p.encode_features(l.erb,l.spec);
      p.encode_recurrent();p.erb_branch(l.mask);p.df_cpu();
      pointwise(s.c0,p.df_skip.w,p.df_skip.bias,s.b,64,10);
      p.finish_cpu(l.coefs,nullptr);
      s.current^=1;
      continue;
    }
    if(dec){
      if(l.filtered)std::copy_n(a+3522,322,l.filtered);
      else{
        std::copy_n(a+2528,32,l.mask);std::copy_n(a+2560,640,l.coefs);
      }
      p.filter_resident=l.history!=nullptr;
    }else{
      if(enc){
        std::copy_n(a+480,512,s.e0);std::copy_n(a+992,256,s.e1);
        std::copy_n(a+1248,128,s.e2);std::copy_n(a+1376,128,s.e3);
        pointwise(a+1504,p.df_skip.w,p.df_skip.bias,s.b,64,10);
        swap_axes<64,10>(s.b,l.coefs);
      }
      p.erb_output(device.erb_projection()+128*i,l.mask);
      const auto* y=device.projection()+640*i;
      for(int k=0;k<640;++k)l.coefs[k]+=y[k];
    }
    p.bank^=1;
  }
  return used;
}

bool HushPlan::run_synchronized(std::span<const Lane> lanes,HushDFMetal& device,bool full,HushGPUPlan plan) {
  // Reject before advancing convolution histories or writing shared buffers.
  if (device.busy()) throw std::logic_error("Hush DF command in flight");
  if (!full || !device.tensor_enabled()) plan=HushGPUPlan::Shader;
  if (full && !device.full_enabled()) throw std::invalid_argument("missing GRU pipelines");
  if (lanes.empty() || lanes.size()>device.capacity())
    throw std::invalid_argument("invalid synchronized Hush batch size");
  for (std::size_t i=0;i<lanes.size();++i) {
    const auto& l=lanes[i];
    if (!l.plan || !l.erb || !l.spec || !l.mask || !l.coefs ||
        &l.plan->impl_->model!=&device.model())
      throw std::invalid_argument("invalid synchronized Hush lane");
    for (std::size_t j=0;j<i;++j)
      if (lanes[j].plan==l.plan) throw std::invalid_argument("duplicate Hush history");
  }
  if(full && device.healthy() && device.residency())
    return run_resident(lanes,device,plan);
  for(const auto& l:lanes){
    if(l.history)l.plan->sync_filter(*l.history);
    l.plan->impl_->restore();
  }
  if (!device.healthy()) {
    for (const auto& l:lanes) l.plan->run(l.erb,l.spec,l.mask,l.coefs);
    return false;
  }
#ifdef VOICEFLOW_ANE_STUDY
  auto* probe=vfane::experiment;
  if(probe){
    if(!full || lanes.size()>probe->rows.size()) throw std::invalid_argument("ANE study batch");
    for(std::size_t i=0;i<lanes.size();++i){
      const auto& l=lanes[i];auto& p=*l.plan->impl_;auto& s=p.ws;
      if(probe->enc)p.advance_windows(l.erb,l.spec);
      probe->rows[i]={s.erb_window,s.spec_window,s.e0,s.e1,s.e2,s.e3,s.c0,s.a,l.mask};
    }
    if(probe->enc)probe->encode(lanes.size());
  }
#endif
  // The two decoder branches are independent. Keep the old DF states intact
  // until the command has completed, so a failure needs no history rollback.
  for (std::size_t i=0;i<lanes.size();++i) {
    const auto& l=lanes[i];
    auto& p=*l.plan->impl_;
    auto& s=p.ws;
#ifdef VOICEFLOW_ANE_STUDY
    if(probe&&probe->enc)p.finish_features();
    else
#endif
    p.encode_features(l.erb,l.spec);
    if (full) {
      std::copy_n(s.a,128,device.encoded()+i*128);
      auto* extra=device.extra_previous()+i*512;
      std::copy_n(s.state[s.current][0],256,extra);
      std::copy_n(s.state[s.current][1],256,extra+256);
    } else {
      p.encode_recurrent();
      project(s.emb,p.df_in.w,device.inputs()+i*256,8,16,32,true);
    }
    auto* prev=device.previous()+i*768;
    std::copy_n(s.state[s.current][2],256,prev);
    std::copy_n(s.state[s.current][3],256,prev+256);
    std::copy_n(p.df_state(s.current),256,prev+512);
  }
  bool used=true;
#ifdef VOICEFLOW_ANE_STUDY
  if(probe && probe->recurrent)
    probe->recur(lanes.size(),device.encoded(),device.extra_previous(),device.previous());
  else
#endif
  try { if (full) device.submit_full(lanes.size(),plan); else device.submit(lanes.size()); }
  catch(const std::exception&) { used=false; }
  for(const auto& l:lanes) {
    auto& p=*l.plan->impl_;
    if (full) {
      // Store the channel-major residual in otherwise unused ERB scratch.
      // The input to the encoder recurrence still lives in ws.a on failure.
      pointwise(p.ws.c0,p.df_skip.w,p.df_skip.bias,p.ws.b,64,10);
      swap_axes<64,10>(p.ws.b,l.coefs);
    } else {
      p.erb_branch(l.mask);
      pointwise(p.ws.c0,p.df_skip.w,p.df_skip.bias,p.ws.b,64,10);
    }
  }
  const float *new_states=nullptr,*proj=nullptr,*extra_states=nullptr,*erb_proj=nullptr;
#ifdef VOICEFLOW_ANE_STUDY
  if(probe && probe->recurrent){
    new_states=probe->states;proj=probe->projection;extra_states=probe->extra;erb_proj=probe->erb;
  } else
#endif
  if (used) {
    try { device.wait();
      new_states=device.next();proj=device.projection();
      if(full){extra_states=device.extra_next();erb_proj=device.erb_projection();}
     }
    catch(const std::exception&) { used=false; }
  }
  if (used) {
    const auto finite=[](const float* x,std::size_t n){
      return std::all_of(x,x+n,[](float v){return std::isfinite(v);});
    };
    used=finite(new_states,768*lanes.size()) && finite(proj,640*lanes.size()) &&
         (!full || (finite(extra_states,512*lanes.size()) &&
                    finite(erb_proj,128*lanes.size())));
  }
#ifdef VOICEFLOW_ANE_STUDY
  if(used && probe && probe->dec)probe->decode(lanes.size(),erb_proj);
#endif
  if (!used) {
    // Keep a healthy shader queue after an isolated tensor failure. The
    // old recurrent state is still intact for the CPU recovery below.
    if (plan!=HushGPUPlan::Shader && device.healthy()) device.quarantine_tensor();
    else device.quarantine();
  }
  for (std::size_t i=0;i<lanes.size();++i) {
    const auto& l=lanes[i];
    auto& p=*l.plan->impl_;
    auto& s=p.ws;
    if (used) {
      const auto* h=new_states+768*i;
      const auto* y=proj+640*i;
      std::copy_n(h,256,s.state[1-s.current][2]);
      std::copy_n(h+256,256,s.state[1-s.current][3]);
      std::copy_n(h+512,256,p.df_state(1-s.current));
      if (full) {
        const auto* extra=extra_states+i*512;
        std::copy_n(extra,256,s.state[1-s.current][0]);
        std::copy_n(extra+256,256,s.state[1-s.current][1]);
#ifdef VOICEFLOW_ANE_STUDY
        if(!probe||!probe->dec)
#endif
        p.erb_output(erb_proj+i*128,l.mask);
        for(int k=0;k<640;++k) l.coefs[k]+=y[k];
      } else {
        for(int k=0;k<640;++k) l.coefs[k]=y[k]+s.b[(k%10)*64+k/10];
      }
    } else {
      if (full) {
        p.encode_recurrent();
        p.erb_branch(l.mask);
        pointwise(s.c0,p.df_skip.w,p.df_skip.bias,s.b,64,10);
      }
      p.df_cpu();
      p.finish_cpu(l.coefs,nullptr);
    }
    s.current=1-s.current;
  }
  return used;
}

std::unique_ptr<HushPlan> HushPlan::compile(const HushModel& model) {
  if (!matches_hush_topology(model) || !find_hush_df_projection(model.df_decoder)) return {};
  return std::unique_ptr<HushPlan>(new HushPlan(model));
}
HushPlan::HushPlan(const HushModel& model):impl_(std::make_unique<Impl>(model)) {}
HushPlan::HushPlan(std::unique_ptr<Impl> p):impl_(std::move(p)) {}
const HushModel& HushPlan::model() const {return impl_->model;}
std::unique_ptr<HushPlan> HushPlan::fresh() const {
  return std::unique_ptr<HushPlan>(new HushPlan(std::make_unique<Impl>(
      static_cast<const HushBindings&>(*impl_))));
}
HushPlan::~HushPlan()=default;
std::size_t HushPlan::workspace_bytes() const { return sizeof(Workspace); }
bool HushPlan::prepare_shared_input() {
  if(impl_->shared[0])return true;
  try {
    auto a=std::make_unique<SharedProjectionInput>(), b=std::make_unique<SharedProjectionInput>();
    std::copy_n(impl_->df_state(0),256,a->data());std::copy_n(impl_->df_state(1),256,b->data());
    impl_->shared[0]=std::move(a);impl_->shared[1]=std::move(b);return true;
  }catch(const std::exception&){return false;} // keep the ordinary staged path
}
void HushPlan::reset() {
  impl_->release_row();
  impl_->ws={};impl_->cursor={};
  for(auto& slot:impl_->shared)if(slot)std::fill_n(slot->data(),256,0.f);
}
void HushPlan::run(const float* erb,const float* spec,float* mask,float* coefs,ProjectionRouter* router) {
  if (!erb || !spec || !mask || !coefs) throw std::invalid_argument("missing Hush step buffer");
  impl_->run(erb,spec,mask,coefs,router);
}

void HushPlan::advance_state(const float* erb, const float* spec) {
  if (!erb || !spec) throw std::invalid_argument("missing Hush step features");
  impl_->run(erb, spec, nullptr, nullptr);
}

void HushPlan::import_state(const OnnxStreamState& encoder, const OnnxStreamState& erb,
                            const OnnxStreamState& df) {
  if (encoder.padding.size() != 2 || encoder.recurrent.size() != 1 ||
      !erb.padding.empty() || erb.recurrent.size() != 1 ||
      !df.padding.empty() || df.recurrent.size() != 3)
    throw std::invalid_argument("incomplete Hush stream state");
  auto read = [](const auto& tensors, const char* name, const Shape& shape) {
    const auto it = tensors.find(name);
    if (it == tensors.end()) throw std::invalid_argument("missing Hush state tensor");
    const auto& t = it->second;
    if (t.dtype() != DType::Float32 || t.shape() != shape || !t.is_contiguous() ||
        !t.has_storage_for(t.numel()))
      throw std::invalid_argument("invalid Hush state layout");
    const auto* data = t.template data<float>();
    if (reinterpret_cast<std::uintptr_t>(data) % alignof(float))
      throw std::invalid_argument("misaligned Hush state");
    if (!std::all_of(data, data + t.numel(), [](float f) { return std::isfinite(f); }))
      throw std::invalid_argument("non-finite Hush state");
    return data;
  };
  const auto* a = read(encoder.padding, "/erb_conv0/erb_conv0.0/Pad", {1, 1, 2, 32});
  const auto* b = read(encoder.padding, "/df_conv0/df_conv0.0/Pad", {1, 2, 2, 64});
  const Shape shape{1, 1, 256};
  const float* previous[] = {
      read(encoder.recurrent, "/emb_gru/gru/GRU", shape),
      read(erb.recurrent, "/emb_gru/gru/GRU", shape),
      read(df.recurrent, "/df_gru/gru/GRU", shape),
      read(df.recurrent, "/df_gru/gru/GRU_1", shape),
      read(df.recurrent, "/df_gru/gru/GRU_2", shape)};
  impl_->release_row();
  // advance() shifts the last two rows to the front before appending input.
  auto& s = impl_->ws;
  std::copy_n(a, 64, s.erb_window + 32);
  for (int c = 0; c < 2; ++c) std::copy_n(b + c * 128, 128, s.spec_window + c * 192 + 64);
  for (int i = 0; i < 5; ++i) std::copy_n(previous[i], 256, i==4?impl_->df_state(0):s.state[0][i]);
  s.current = 0;
}

void HushPlan::export_state(OnnxStreamState& encoder, OnnxStreamState& erb, OnnxStreamState& df) const {
  const auto& s=impl_->ws;
  const auto* committed=impl_->row?impl_->row->at(impl_->bank):nullptr;
  const auto* windows=impl_->conv_resident?committed:nullptr;
  auto cell=[&](int i)->const float*{
    if(committed)return committed+256*i;
    return i==4?impl_->df_state(s.current):s.state[s.current][i];
  };
  auto history=[](const float* data,std::size_t count,const Shape& shape){
    auto t=Tensor::empty(shape);
    std::copy_n(data,count,t.data<float>());
    return t;
  };
  encoder.padding["/erb_conv0/erb_conv0.0/Pad"]=history(windows?windows+1280:s.erb_window+32,64,{1,1,2,32});
  auto pad=Tensor::empty({1,2,2,64});
  for(int c=0;c<2;++c) std::copy_n(windows?windows+1344+128*c:s.spec_window+c*192+64,128,pad.data<float>()+c*128);
  encoder.padding["/df_conv0/df_conv0.0/Pad"]=std::move(pad);
  encoder.recurrent["/emb_gru/gru/GRU"]=history(cell(0),256,{1,1,256});
  erb.recurrent["/emb_gru/gru/GRU"]=history(cell(1),256,{1,1,256});
  for(int i=0;i<3;++i) {
    std::string key="/df_gru/gru/GRU";
    if (i) key+="_"+std::to_string(i);
    df.recurrent[key]=history(cell(2+i),256,{1,1,256});
  }
}
}  // namespace runtime
