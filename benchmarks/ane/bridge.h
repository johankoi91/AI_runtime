#pragma once
// This interface is compiled into the standalone experiment only.
#include <array>
#include <cstddef>
namespace vfane {
struct Row {
  float *erb,*spec,*e0,*e1,*e2,*e3,*c0,*c1,*mask;
};
struct Override {
  bool enc=false,dec=false,recurrent=false;
  const float *extra=nullptr,*states=nullptr,*erb=nullptr,*projection=nullptr;
  std::array<Row,128> rows{};
  virtual void recur(std::size_t n,const float* x,const float* initial,const float* prev)=0;
  virtual void encode(std::size_t n)=0;
  virtual void decode(std::size_t n,const float* projected)=0;
};
inline thread_local Override* experiment=nullptr;
}
