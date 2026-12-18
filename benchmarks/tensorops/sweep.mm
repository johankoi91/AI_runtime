// Isolated matrix study. No biases, recurrent gates, audio I/O or activation.
// Logical product: Y[B,M] = X[B,K] * transpose(W[M,K]).
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "runtime/detail/hush_topology.h"
#include "runtime/hush_model.h"

namespace {
using Data=std::vector<float>;
using Stamp=std::chrono::steady_clock;
using Buffer=id<MTLBuffer>;
using Pipeline=id<MTLComputePipelineState>;
enum Method { CPU, FloatShader, HalfShader, Tensor, TensorIO, Count };
const char* names[]={"accelerate_fp32","shader_fp32","shader_fp16","tensor_fp16","tensor_fp16_io"};
void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
double cpu_us(){
  rusage r{};
  check(!getrusage(RUSAGE_SELF,&r),"getrusage");
  return 1e6*(r.ru_utime.tv_sec+r.ru_stime.tv_sec)+r.ru_utime.tv_usec+r.ru_stime.tv_usec;
}
NSString* host(const char* key){
  char buf[256]{};
  size_t n=sizeof(buf);
  check(!sysctlbyname(key,buf,&n,nullptr,0),"sysctl");
  return @(buf);
}
NSString* digest(const Data& data){
  unsigned char raw[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.data(),CC_LONG(data.size()*sizeof(float)),raw);
  auto* hex=[NSMutableString string];
  for(auto c:raw)[hex appendFormat:@"%02x",c];
  return hex;
}
constexpr char shaders[]=R"msl(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Four streams per SIMD-group column. The four projections share a weight load.
template<class T>
inline void project(device const T* w, device const T* x, device float* y,
                    uint4 d, uint2 tile, ushort lane, ushort group){
    uint m=d.x, n=d.y, stride=d.z/4;
    uint j=tile.x*4+group, base=tile.y*4;
    uint4 rows=min(uint4(n-1),uint4(base)+uint4(0,1,2,3))*stride;
    float4 acc=0.0f;
    for(uint i=lane;i<stride;i+=32){
        float4 v=float4(w[j*stride+i]);
        acc+=float4(dot(v,float4(x[rows.x+i])),dot(v,float4(x[rows.y+i])),
                    dot(v,float4(x[rows.z+i])),dot(v,float4(x[rows.w+i])));
    }
    acc=simd_sum(acc);
    if(lane<4&&base+lane<n)y[(base+lane)*m+j]=acc[lane];
}
kernel void s32(device const float4* w [[buffer(0)]],device const float4* x [[buffer(1)]],
                device float* y [[buffer(2)]],constant uint4& d [[buffer(3)]],
                uint2 g [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_simdgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]]){
    project(w,x,y,d,g,tid,sg);
}
kernel void s16(device const half4* w [[buffer(0)]],device const half4* x [[buffer(1)]],
                device float* y [[buffer(2)]],constant uint4& d [[buffer(3)]],
                uint2 g [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_simdgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]]){
    project(w,x,y,d,g,tid,sg);
}
// d = [M,B,K,roundUp(B,32)]. All measured M are multiples of 64.
kernel void gemm(device half* w [[buffer(0)]],device half* x [[buffer(1)]],
                 device float* y [[buffer(2)]],constant uint4& d [[buffer(3)]],
                 uint2 g [[threadgroup_position_in_grid]]){
    using dims=dextents<int,2>;
    tensor<device half,dims,tensor_inline> W(w,dims(int(d.z),int(d.x)));
    tensor<device half,dims,tensor_inline> X(x,dims(int(d.w),int(d.z)));
    tensor<device float,dims,tensor_inline> Y(y,dims(int(d.w),int(d.x)));
    auto a=W.slice(0,int(g.x)*64);
    auto b=X.slice(int(g.y)*32,0);
    auto c=Y.slice(int(g.y)*32,int(g.x)*64);
    constexpr auto desc=matmul2d_descriptor(64,32,static_cast<int>(dynamic_extent),false,false,false);
    matmul2d<desc,execution_simdgroups<4>> op;
    op.run(a,b,c);
}
kernel void pack_x(device const float* x [[buffer(0)]],device half* y [[buffer(1)]],
                   constant uint4& d [[buffer(3)]],uint2 p [[thread_position_in_grid]]){
    if(p.x<d.w&&p.y<d.z)y[p.y*d.w+p.x]=p.x<d.y?half(x[p.x*d.z+p.y]):half(0);
}
kernel void unpack_y(device const float* x [[buffer(0)]],device float* y [[buffer(1)]],
                     constant uint4& d [[buffer(3)]],uint2 p [[thread_position_in_grid]]){
    if(p.x<d.x&&p.y<d.y)y[p.y*d.x+p.x]=x[p.x*d.w+p.y];
}
)msl";

struct Device {
  id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue=[gpu newCommandQueue];
  Pipeline f32,f16,gemm,pack,unpack;
  Device(){
    check(queue!=nil,"Metal unavailable");
    auto* options=[MTLCompileOptions new];
    if(@available(macOS 26.0,*))options.languageVersion=MTLLanguageVersion4_0;
    else throw std::runtime_error("Metal 4 required");
    NSError* error=nil;
    auto lib=[gpu newLibraryWithSource:[NSString stringWithUTF8String:shaders] options:options error:&error];
    if(!lib)throw std::runtime_error(error.localizedDescription.UTF8String);
    auto compile=[&](NSString* key){
      NSError* problem=nil;
      auto fn=[lib newFunctionWithName:key];
      check(fn!=nil,"missing MSL function");
      auto p=[gpu newComputePipelineStateWithFunction:fn error:&problem];
      if(!p)throw std::runtime_error(problem.localizedDescription.UTF8String);
      check(p.threadExecutionWidth==32&&p.maxTotalThreadsPerThreadgroup>=128,"SIMD width");
      return p;
    };
    f32=compile(@"s32"); f16=compile(@"s16"); gemm=compile(@"gemm");
    pack=compile(@"pack_x"); unpack=compile(@"unpack_y");
  }
  Buffer buffer(size_t bytes){
    auto b=[gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    check(b!=nil&&b.contents,"allocation failed");
    return b;
  }
};

Data samples(size_t count,uint32_t seed,float scale){
  Data v(count);
  for(float& x:v){
    seed=1664525u*seed+1013904223u;
    x=(float(seed>>8)/8388608.f-1.f)*scale;
  }
  return v;
}
struct Matrix {
  std::string op;
  unsigned k,m;
  Data w;
  bool control;
  Matrix(const runtime::OnnxGraph& g,int node,int slot,unsigned in,unsigned out,
         const char* tag,bool transpose)
    :op(tag), k(in),m(out),w(k*m),control(false){
    const auto& mat=g.initializer(g.nodes.at(node).inputs.at(slot));
    check(mat.values.size()==w.size(),"wrong Hush weight size");
    for(size_t j=0;j<m;++j)for(size_t i=0;i<k;++i)
      w[j*k+i]=mat.values[transpose?i*m+j:j*k+i];
  }
  Matrix():op("synthetic_square"),k(1024),m(1024),w(samples(k*m,92617,.03125f)),control(true){}
};

struct Series {
  std::vector<double> wall,cpu,gpu;
  static double quantile(std::vector<double> a,double p){
    std::sort(a.begin(),a.end());
    return a.at(size_t(std::ceil(p*a.size()))-1);
  }
  static NSArray* list(const std::vector<double>& x){
    auto* a=[NSMutableArray array];
    for(double z:x)[a addObject:@(z)];
    return a;
  }
  NSDictionary* summary(Method method,double useful,double err,double rounded,double rms)const{
    bool metal=method!=CPU;
    return @{@"method":@(names[method]), @"rounds":@(wall.size()),
      @"wall_us":list(wall), @"cpu_us":list(cpu), @"gpu_us":list(gpu),
      @"wall_p50_us":@(quantile(wall,.5)), @"wall_p95_us":@(quantile(wall,.95)),
      @"cpu_p50_us":@(quantile(cpu,.5)),
      @"gpu_p50_us":metal?(id)@(quantile(gpu,.5)):(id)NSNull.null,
      @"wall_gflops":@(useful/quantile(wall,.5)/1000.),
      @"gpu_gflops":metal?(id)@(useful/quantile(gpu,.5)/1000.):(id)NSNull.null,
      @"fp32_max_abs":@(err), @"fp32_rmse":@(rms), @"matched_input_max_abs":@(rounded)};
  }
};
struct Study {
  Device& device;
  const Matrix& matrix;
  const unsigned n,padded;
  const Data input;
  Data cpu_out,ref,ref_half;
  Buffer x32,w32,x16,w16,packed,product,output;
  std::array<Series,Count> times;

  Study(Device& dev,const Matrix& a,unsigned batch)
    :device(dev),matrix(a),n(batch),padded((n+31)/32*32),
     input(samples(n*a.k,8721u+a.k*257u+a.m,.48f)),cpu_out(n*a.m),
     ref(n*a.m),ref_half(n*a.m){
    x32=device.buffer(input.size()*4); w32=device.buffer(a.w.size()*4);
    x16=device.buffer(input.size()*2); w16=device.buffer(a.w.size()*2);
    packed=device.buffer(a.k*padded*2); product=device.buffer(a.m*padded*4);
    output=device.buffer(a.m*n*4);
    std::copy(input.begin(),input.end(),static_cast<float*>(x32.contents));
    std::copy(a.w.begin(),a.w.end(),static_cast<float*>(w32.contents));
    auto* h=static_cast<__fp16*>(packed.contents);
    std::fill_n(h,a.k*padded,static_cast<__fp16>(0));
    auto* xh=static_cast<__fp16*>(x16.contents);
    auto* wh=static_cast<__fp16*>(w16.contents);
    for(size_t i=0;i<input.size();++i)xh[i]=static_cast<__fp16>(input[i]);
    for(size_t i=0;i<a.w.size();++i)wh[i]=static_cast<__fp16>(a.w[i]);
    for(size_t j=0;j<n;++j)for(size_t i=0;i<a.k;++i)h[i*padded+j]=xh[j*a.k+i];
    // Two independent float64 reference products. The second isolates
    // arithmetic error after quantizing inputs, separate from FP16 rounding.
    auto reference=[&](auto* x,auto* w,Data& target){
      std::vector<double> dx(x,x+input.size()),dw(w,w+a.w.size()),y(n*a.m);
      cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,int(n),int(a.m),int(a.k),
                  1.,dx.data(),int(a.k),dw.data(),int(a.k),0.,y.data(),int(a.m));
      std::copy(y.begin(),y.end(),target.begin());
    };
    reference(input.data(),a.w.data(),ref);
    reference(xh,wh,ref_half);
  }
  double dispatch(Method method){
    const unsigned m=matrix.m,k=matrix.k;
    if(method==CPU){
      cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,int(n),int(m),int(k),
                  1.f,input.data(),int(k),matrix.w.data(),int(k),0.f,cpu_out.data(),int(m));
      return 0;
    }
    auto cmd=[device.queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    check(enc!=nil,"command encoder");
    uint32_t dims[]={m,n,k,padded};
    auto bind=[&](Pipeline p,Buffer a,Buffer b,Buffer c){
      [enc setComputePipelineState:p];
      [enc setBuffer:a offset:0 atIndex:0];
      [enc setBuffer:b offset:0 atIndex:1];
      if(c)[enc setBuffer:c offset:0 atIndex:2];
      [enc setBytes:dims length:sizeof(dims) atIndex:3];
    };
    auto threads=MTLSizeMake(128,1,1);
    auto grid=[&](unsigned i,unsigned j){
      [enc dispatchThreadgroups:MTLSizeMake(i,j,1) threadsPerThreadgroup:threads];
    };
    if(method==TensorIO){
      bind(device.pack,x32,packed,nil);
      [enc dispatchThreads:MTLSizeMake(padded,k,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    if(method==Tensor||method==TensorIO){
      bind(device.gemm,w16,packed,product);
      grid(m/64,padded/32);
      if(method==TensorIO){
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        bind(device.unpack,product,output,nil);
        [enc dispatchThreads:MTLSizeMake(m,n,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];
      }
    } else {
      if(method==FloatShader)bind(device.f32,w32,x32,output);
      else bind(device.f16,w16,x16,output);
      grid(m/4,(n+3)/4);
    }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if(cmd.status!=MTLCommandBufferStatusCompleted)
      throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
    double dt=1e6*(cmd.GPUEndTime-cmd.GPUStartTime);
    check(std::isfinite(dt)&&dt>0.0,"unavailable GPU timing");
    return dt;
  }
  void time(Method method){
    auto& t=times[method];
    double c0=cpu_us();
    auto before=Stamp::now();
    double dt;
    @autoreleasepool {dt=dispatch(method);}
    auto after=Stamp::now();
    double c1=cpu_us();
    t.wall.push_back(std::chrono::duration<double,std::micro>(after-before).count());
    t.cpu.push_back(c1-c0);
    if(method!=CPU)t.gpu.push_back(dt);
  }
  NSDictionary* run(int rounds){
    for(unsigned warm=0;warm<5;++warm)for(int i=0;i<Count;++i){
      @autoreleasepool {dispatch(Method(i));}
    }
    for(int i=0;i<rounds;++i)for(int j=0;j<Count;++j)
      time(Method((i+j)%Count));
    const double ops=2.*matrix.k*matrix.m*n;
    NSMutableArray* rows=[NSMutableArray array];
    for(int index=0;index<Count;++index){
      auto method=Method(index);
      @autoreleasepool {
        // Poison the destination to expose missing tiles or incomplete writes.
        auto* out=static_cast<float*>((method==Tensor?product:output).contents);
        auto count=matrix.m*(method==Tensor?padded:n);
        if(method==CPU)out=cpu_out.data();
        std::fill_n(out,count,std::numeric_limits<float>::quiet_NaN());
        if(method==TensorIO)std::fill_n(static_cast<__fp16*>(packed.contents),matrix.k*padded,
                                      static_cast<__fp16>(std::numeric_limits<float>::quiet_NaN()));
        dispatch(method);
        double worst=0,matched=0,sse=0;
        for(size_t i=0;i<n;++i)for(size_t j=0;j<matrix.m;++j){
          auto idx=i*matrix.m+j;
          double v=out[method==Tensor?j*padded+i:idx];
          check(std::isfinite(v),"incomplete or nonfinite GEMM");
          worst=std::max(worst,std::abs(v-ref[idx]));
          sse+=(v-ref[idx])*(v-ref[idx]);
          matched=std::max(matched,std::abs(v-(method>=HalfShader?ref_half:ref)[idx]));
        }
        check(matched<=.0002,"GEMM does not match same-precision reference");
        [rows addObject:times[method].summary(method,ops,worst,matched,std::sqrt(sse/(n*matrix.m)))];
      }
    }
    return @{@"op":@(matrix.op.c_str()),@"m":@(matrix.m),@"k":@(matrix.k),
      @"batch":@(n),@"padded_batch":@(padded),@"useful_flops":@(ops),
      @"tensor_tile_flops":@(2.*matrix.k*matrix.m*padded),
      @"synthetic_weights":@(matrix.control),@"weight_sha256":digest(matrix.w),
      @"input_sha256":digest(input),@"methods":rows};
  }
};
} // namespace

int main(int argc,char** argv){
  @autoreleasepool{
    try{
      check(argc==2||argc==3,"usage: sweep MODEL [rounds]");
      const int rounds=argc==3?std::stoi(argv[2]):21;
      check(rounds>=3&&rounds<=2000,"rounds must be 3..2000");
      check([host("machdep.cpu.brand_string") isEqualToString:@"Apple M5 Pro"],"M5 Pro required");
      check(std::string(std::getenv("VECLIB_MAXIMUM_THREADS")?:"")=="1",
            "run with VECLIB_MAXIMUM_THREADS=1");
      auto model=runtime::HushModel::load(argv[1]);
      check(runtime::matches_hush_topology(model),"unsupported Hush topology");
      Device device;
      NSArray* shape_names=@[@"enc.108",@"enc.146",@"df.38.W",@"df.38.R",@"df.73",@"synthetic_square"];
      const Matrix matrices[]={
        {model.encoder,108,1,128,256,"enc.108",true},
        {model.encoder,146,1,256,128,"enc.146",true},
        {model.df_decoder,38,1,256,768,"df.38.W",false},
        {model.df_decoder,38,2,256,768,"df.38.R",false},
        {model.df_decoder,73,1,256,640,"df.73",true},
        Matrix{},
      };
      NSMutableArray* runs=[NSMutableArray array];
      for(auto& mat:matrices)for(const unsigned n:{1u,4u,8u,16u,32u,64u,128u,1024u}){
        if(n==1024&&!mat.control)continue;
        @autoreleasepool {
          std::cerr<<mat.op<<" "<<n<<std::endl;
          [runs addObject:Study(device,mat,n).run(rounds)];
        }
      }
      NSDictionary* data=@{
        @"device":device.gpu.name,@"chip":host("machdep.cpu.brand_string"),@"os":host("kern.osproductversion"),
        @"rounds":@(rounds),@"warmup_per_method":@5,@"shapes":shape_names,
        @"clock":@"Back-to-back single GEMM. CPU time from process getrusage, wall includes command creation and wait. GPU time from MTLCommandBuffer.",
        @"scope":@"Real Hush weights except synthetic_square. Deterministic synthetic activations in [-0.48,0.48). No bias or activation functions.",
        @"precision":@"Accelerate and shader_fp32 use FP32. shader_fp16 and tensor_fp16 use rounded FP16 inputs and FP32 accumulation and outputs.",
        @"packing":@"All weights prepacked. tensor_fp16 prepacked input and native M x padded_B output. tensor_fp16_io includes input conversion, transpose, zero-fill and output transpose.",
        @"reference":@"FP64 DGEMM rounded to FP32. matched_input_max_abs compares equal input precision; fp32_max_abs includes quantization.",
        @"runs":runs};
      auto* json=[NSJSONSerialization dataWithJSONObject:data options:NSJSONWritingSortedKeys error:nullptr];
      check(json!=nil,"serialization failed");
      std::cout.write(static_cast<const char*>(json.bytes),json.length)<<'\n';
    }catch(const std::exception& ex){std::cerr<<ex.what()<<'\n';return 1;}
  }
}
