#pragma once
// Per-stream double banks are shared Metal storage. Gather/scatter stays on
// the GPU; no stream is identified by a transient row number across hops.
struct Resident {
  struct Storage {Buffer banks;};
  std::shared_ptr<Storage> store=std::make_shared<Storage>();
  std::vector<std::shared_ptr<HushHistory>> rows;
  size_t next_row=0; // only the owner of the Metal reservation advances this
  Buffer data, ids, bands, failed;
  Pipeline gather, finish;
  unsigned level;
  std::unique_ptr<HushConvMetal> conv;
  bool encode() const { return level==2 || level==4; }
  bool decode() const { return level>=3; }
  static constexpr char code[]=R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void gather_history(device const float* banks [[buffer(0)]],device const uint* ids [[buffer(1)]],
 device float* early [[buffer(2)]],device float* df [[buffer(3)]],device float* data [[buffer(4)]],
 constant uint& level [[buffer(5)]], uint r [[threadgroup_position_in_grid]],uint k [[thread_index_in_threadgroup]]) {
  device const float* old=banks+ids[r]*2112;
  device float* row=data+4096*r;
  for(uint i=k;i<512;i+=128)early[r*512+i]=old[i];
  for(uint i=k;i<768;i+=128)df[r*768+i]=old[512+i];
  if(level==2 || level==4){
    if(k<64)row[k]=old[1280+k];
    if(k<32)row[64+k]=row[3844+k];
    row[96+k]=old[1344+k];row[288+k]=old[1472+k];
    if(k<64){row[224+k]=row[3876+k];row[416+k]=row[3940+k];}
  }
}
inline bool invalid_value(float x){return (as_type<uint>(x)&0x7f800000u)==0x7f800000u;}
kernel void finish_history(device float* banks [[buffer(0)]],device const uint* ids [[buffer(1)]],
 device const float* early [[buffer(2)]],device const float* df [[buffer(3)]],device float* data [[buffer(4)]],
 constant uint& level [[buffer(5)]],device const float* erb [[buffer(6)]],device const float* projection [[buffer(7)]],
 device const uint* bands [[buffer(8)]],device uint* failed [[buffer(9)]],
 uint r [[threadgroup_position_in_grid]],uint k [[thread_index_in_threadgroup]]){
  device const float* old=banks+ids[r]*2112;
  device float* dst=banks+(ids[r]^1u)*2112;
  device float* row=data+r*4096;
  bool bad=invalid_value(erb[r*128+k]);
  for(uint i=k;i<640;i+=128)bad|=invalid_value(projection[r*640+i]);
  for(uint i=k;i<512;i+=128){float x=early[r*512+i];dst[i]=x;bad|=invalid_value(x);}
  for(uint i=k;i<768;i+=128){float x=df[r*768+i];dst[512+i]=x;bad|=invalid_value(x);}
  if(level==2 || level==4){
    if(k<64)dst[1280+k]=row[32+k];
    dst[1344+k]=row[160+k];dst[1472+k]=row[352+k];
  }
  if(level>=3){
    for(uint i=k;i<672;i+=128)bad|=invalid_value(row[2528+i]);
    for(uint i=k;i<384;i+=128)dst[1600+i]=old[1728+i];
    dst[1984+k]=row[3200+k];
    for(uint b=k;b<161;b+=128){
      float re=0,im=0;
      if(b<64){
        for(uint t=0;t<5;t++){
          device const float* p=t==4?row+3200:old+1600+128*t;
          float x=p[2*b],y=p[2*b+1],a=row[2560+10*b+2*t],c=row[2561+10*b+2*t];
          re+=x*a-y*c; im+=x*c+y*a;
        }
      }else{
        float gain=row[2528+bands[b]];
        re=row[3200+2*b]*gain; im=row[3201+2*b]*gain;
      }
      row[3522+2*b]=re;row[3523+2*b]=im;
      bad|=invalid_value(re)||invalid_value(im);
    }
  }
  bool any_bad=simd_any(bad);
  if((k&31u)==0)failed[r*4+k/32]=uint(any_bad);
}
)msl";
  Resident(id<MTLDevice> gpu,const HushModel& model,size_t n,size_t streams,unsigned variant):level(variant){
    store->banks=allocate(gpu,streams*2*HushHistory::stride);
    auto* base=static_cast<float*>(store->banks.contents);
    for(unsigned i=0;i<streams;++i)
      rows.push_back(std::make_shared<HushHistory>(store,base+2*i*HushHistory::stride,i));
    data=allocate(gpu,n*4096);ids=allocate(gpu,n);bands=allocate(gpu,161);failed=allocate(gpu,4*n);
    auto* map=static_cast<unsigned*>(bands.contents);
    HushFrontend front(model.config);
    auto* table=front.erb_projection().data<float>();
    for(unsigned i=0;i<161;++i){
      auto* begin=table+32*i;
      map[i]=unsigned(std::max_element(begin,begin+32)-begin);
    }
    NSError* error=nil;
    auto lib=[gpu newLibraryWithSource:[NSString stringWithUTF8String:code] options:nil error:&error];
    if(!lib)fail("compile history: ",error);
    gather=pipeline(gpu,lib,@"gather_history");finish=pipeline(gpu,lib,@"finish_history");
    if(level>=2)conv=std::make_unique<HushConvMetal>(gpu,model,n);
  }
  void run(id<MTLComputeCommandEncoder> e,size_t n,Buffer early,Buffer df,Buffer erb=nil,Buffer out=nil){
    [e setComputePipelineState:(out?finish:gather)];
    [e setBuffer:store->banks offset:0 atIndex:0];
    [e setBuffer:ids offset:0 atIndex:1];
    [e setBuffer:early offset:0 atIndex:2];
    [e setBuffer:df offset:0 atIndex:3];
    [e setBuffer:data offset:0 atIndex:4];
    [e setBytes:&level length:sizeof(level) atIndex:5];
    if(out){
      [e setBuffer:erb offset:0 atIndex:6];[e setBuffer:out offset:0 atIndex:7];
      [e setBuffer:bands offset:0 atIndex:8];[e setBuffer:failed offset:0 atIndex:9];
    }
    [e dispatchThreadgroups:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    if(!out)[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  size_t workspace(bool actual) const {
    size_t sum=0;
    for(Buffer x : {store->banks,ids,data,bands,failed}) sum+=actual?x.allocatedSize:x.length;
    return sum;
  }
};
