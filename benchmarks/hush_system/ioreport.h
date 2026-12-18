#pragma once
// This is an optional read-only diagnostic for the external macOS benchmark.
// IOReport is not a stable public SDK interface. Only use named simple integer
// counters with explicit units. Device measurements include unrelated activity.
#import <Foundation/Foundation.h>
#include <chrono>
#include <cstdio>
#include <dlfcn.h>

namespace hush_metrics {
class Counters {
  using Dict = CFDictionaryRef;
  using Mutable = CFMutableDictionaryRef;
  using Label = CFStringRef(*)(Dict);
  using Sub = CFTypeRef;
  using Clock = std::chrono::steady_clock;
  void* lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_LOCAL|RTLD_LAZY);
  template<class F> F symbol(const char* name) const {
    return lib ? reinterpret_cast<F>(dlsym(lib,name)) : nullptr;
  }
  Label group=symbol<Label>("IOReportChannelGetGroup");
  Label subgroup=symbol<Label>("IOReportChannelGetSubGroup");
  Label name=symbol<Label>("IOReportChannelGetChannelName");
  Label unit=symbol<Label>("IOReportChannelGetUnitLabel");
  using Subscribe=Sub(*)(CFTypeRef,Mutable,Mutable*,uint64_t,CFTypeRef);
  using Read=Dict(*)(Sub,Mutable,CFTypeRef);
  using Difference=Dict(*)(Dict,Dict,CFTypeRef);
  using Number=int64_t(*)(Dict,int);
  Read read=symbol<Read>("IOReportCreateSamples");
  Difference diff=symbol<Difference>("IOReportCreateSamplesDelta");
  Number value=symbol<Number>("IOReportSimpleGetIntegerValue");
  Sub sub=nullptr;
  Mutable subscribed=nullptr;
  NSDictionary* all=nil;
  NSMutableDictionary* request=nil;
  static NSString* text(Label field,NSDictionary* channel){
    auto* s=(field ? (__bridge NSString*)field((__bridge Dict)channel) : nil) ?: @"";
    return [s stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
  }
  static bool accepted(NSString* g,NSString* n,NSString* u){
    if([g isEqual:@"AMC Stats"] && [u isEqual:@"B"] && [n containsString:@"DCS"])
      return [n hasSuffix:@"RD"]||[n hasSuffix:@"WR"];
    if(![g isEqual:@"Energy Model"])return false;
    return ([n isEqual:@"CPU Energy"]||[n isEqual:@"GPU Energy"]||[n isEqual:@"ANE0"]) &&
           ([u isEqual:@"mJ"]||[u isEqual:@"nJ"]||[u isEqual:@"uJ"]);
  }
 public:
  struct Sample { NSDictionary* data; Clock::time_point time; };
  Counters(){
    auto get=symbol<Dict(*)(uint64_t,uint64_t)>("IOReportCopyAllChannels");
    auto subscribe=symbol<Subscribe>("IOReportCreateSubscription");
    if(!get||!subscribe||!read||!diff||!value)return;
    all=CFBridgingRelease(get(0,0));
    request=[all mutableCopy];
    NSMutableArray* selected=[NSMutableArray array];
    for(NSDictionary* ch in all[@"IOReportChannels"]){
      if(accepted(text(group,ch),text(name,ch),text(unit,ch)))[selected addObject:ch];
    }
    if(!selected.count)return;
    request[@"IOReportChannels"]=selected;
    sub=subscribe(nullptr,(__bridge Mutable)request,&subscribed,0,nullptr);
  }
  ~Counters(){
    if(sub)CFRelease(sub);
    if(subscribed)CFRelease(subscribed);
    if(lib)dlclose(lib);
  }
  Counters(const Counters&)=delete;
  Counters& operator=(const Counters&)=delete;
  NSDictionary* metadata()const{
    auto* dcs=[NSMutableArray array];
    for(NSDictionary* ch in request[@"IOReportChannels"]){
      auto* n=text(name,ch);
      if([n isEqual:@"TOTAL DCS RD"]||[n isEqual:@"TOTAL DCS WR"])
        [dcs addObject:@{@"name":n,@"unit":text(unit,ch),@"group":text(group,ch),
                         @"subgroup":text(subgroup,ch)}];
    }
    return @{@"requested":@([request[@"IOReportChannels"] count]),
      @"subscribed":@([((__bridge NSDictionary*)subscribed)[@"IOReportChannels"] count]),
      @"dcs":dcs};
  }
  void list() const {
    NSArray* items=all[@"IOReportChannels"];
    printf("channels\t%lu\n",(unsigned long)items.count);
    for(NSDictionary* ch in items)
      printf("%s\t%s\t%s\t%s\n",text(group,ch).UTF8String,text(subgroup,ch).UTF8String,
             text(name,ch).UTF8String,text(unit,ch).UTF8String);
  }
  Sample sample()const{
    auto t0=Clock::now();
    auto raw=sub&&subscribed?read(sub,subscribed,nullptr):nullptr;
    return {CFBridgingRelease(raw),t0+(Clock::now()-t0)/2};
  }
  NSDictionary* delta(const Sample& a,const Sample& b) const{
    double seconds=std::chrono::duration<double>(b.time-a.time).count();
    NSMutableDictionary* raw=[NSMutableDictionary dictionary];
    NSMutableDictionary* units=[NSMutableDictionary dictionary];
    auto* d=[@{@"duration_s":@(seconds),@"raw":raw,@"units":units} mutableCopy];
    if(!a.data||!b.data||!(seconds>0))return d;
    NSDictionary* change=CFBridgingRelease(diff((__bridge Dict)a.data,(__bridge Dict)b.data,nullptr));
    for(NSDictionary* ch in change[@"IOReportChannels"]){
      NSString* n=text(name,ch),*u=text(unit,ch);
      if(!accepted(text(group,ch),n,u))continue;
      int64_t count=value((__bridge Dict)ch,0);
      if(count<0||raw[n])continue;
      raw[n]=@(count);units[n]=u;
      if([n isEqual:@"TOTAL DCS RD"])d[@"read_bytes"]=@(count);
      else if([n isEqual:@"TOTAL DCS WR"])d[@"write_bytes"]=@(count);
      else if(![u isEqual:@"B"]) {
        NSString* key=[n isEqual:@"CPU Energy"]?@"cpu_mj":[n isEqual:@"GPU Energy"]?@"gpu_mj":@"ane_mj";
        d[key]=@(count*([u isEqual:@"mJ"]?1.:[u isEqual:@"nJ"]?1e-6:1e-3));
      }
    }
    // M5 Pro can enumerate the PMGR channels and return flat zero values
    // while powermetrics measures active CPU power. Retain the raw observation
    // for diagnosis but exclude unverifiable rail values from derived metrics.
    if(![d[@"cpu_mj"] doubleValue]){
      [d removeObjectsForKeys:@[@"cpu_mj",@"gpu_mj",@"ane_mj"]];
    }
    return d;
  }
};
} // namespace hush_metrics
