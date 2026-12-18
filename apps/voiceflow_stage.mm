#import <Cocoa/Cocoa.h>
#import <AVFoundation/AVFoundation.h>
#import <WebKit/WebKit.h>

#include <cstdio>
#include <cstdlib>
#include <memory>

#include "voiceflow_live.h"
#include "voiceflow_mic_session.h"
#include "voiceflow_monitor.h"

namespace {
[[noreturn]] void finishCheck(NSDictionary* report) {
  NSData* bytes = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:nil];
  if (bytes) std::fwrite(bytes.bytes, 1, bytes.length, stdout);
  else std::fputs("{\"ok\":false,\"message\":\"Invalid report\"}", stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
  std::exit(bytes && [report[@"ok"] boolValue] ? 0 : 1);
}

bool validCount(id count) {
  return [count isKindOfClass:NSNumber.class] &&
         CFGetTypeID((__bridge CFTypeRef)count) != CFBooleanGetTypeID() &&
         [@[@1, @2, @4, @8, @16, @32] containsObject:count];
}

bool monitorSettings(NSDictionary* body, MonitorSettings& result) {
  for (NSString* key in @[@"db",@"track"]) {
    id value=body[key];
    if (![value isKindOfClass:NSNumber.class] ||
        CFGetTypeID((__bridge CFTypeRef)value)==CFBooleanGetTypeID() ||
        [value doubleValue]!=[value intValue]) return false;
  }
  id mute=body[@"mute"];
  if (![mute isKindOfClass:NSNumber.class] ||
      CFGetTypeID((__bridge CFTypeRef)mute)!=CFBooleanGetTypeID()) return false;
  result = {[body[@"db"] intValue],[body[@"track"] intValue],bool([mute boolValue])};
  return result.db>=-30 && result.db<=0 && result.track>=0 && result.track<=2;
}
}  // namespace

@interface VoiceFlowStage : NSObject <NSApplicationDelegate, NSWindowDelegate,
    WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler> {
  std::shared_ptr<std::atomic_bool> _cancel, _microphone;
  BOOL _awaitingPermission;
  std::shared_ptr<VoiceFlowLoad> _load;
  std::shared_ptr<MonitorControls> _monitor;
  dispatch_group_t _worker;
  BOOL _closing, _initialized, _sawProgress;
  int _controlStep;
}
@property(nonatomic) BOOL checking;
@property(nonatomic) BOOL checkMic;
@property(nonatomic) BOOL checkMonitor;
@property(nonatomic) BOOL checkWebAudio;
@property(nonatomic,strong) NSDictionary* webAudioStatus;
@property(nonatomic,copy) NSString* renderDirectory;
@property(nonatomic) BOOL checkElastic;
@property(nonatomic) BOOL checkControls;
@property(nonatomic) BOOL openMic;
@property(nonatomic, strong) NSURL* page;
@property(nonatomic, strong) NSWindow* window;
@property(nonatomic, strong) WKWebView* view;
@end

@implementation VoiceFlowStage
- (void)fail:(NSString*)why {
  if (_closing) return;
  NSString* message = why ? why : @"无法打开内置演示。";
  if (self.checking) finishCheck(@{@"ok":@NO, @"message":message});
  NSAlert* alert = [NSAlert new];
  alert.messageText = @"声流演示无法继续";
  alert.informativeText = message;
  [alert runModal];
  [NSApp terminate:nil];
}

- (void)applicationDidFinishLaunching:(NSNotification*)note {
  _worker = dispatch_group_create();
  self.page = [NSBundle.mainBundle URLForResource:@"index" withExtension:@"html"];
  if (!self.page) { [self fail:@"未找到内置演示页面。"]; return; }
  if (self.checking)
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 45 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
      [self fail:@"WebKit 实测按钮或结果回调超时。"];
    });
  WKWebViewConfiguration* config = [WKWebViewConfiguration new];
  config.websiteDataStore = WKWebsiteDataStore.nonPersistentDataStore;
  config.preferences.javaScriptCanOpenWindowsAutomatically = NO;
  config.allowsAirPlayForMediaPlayback = NO;
  config.mediaTypesRequiringUserActionForPlayback = WKAudiovisualMediaTypeNone;
  // The document also restricts resource loads via CSP. Block network requests
  // independently at the WebKit layer before exposing the native message bridge.
  NSString* rules = @"[{\"trigger\":{\"url-filter\":\"^https?://\"},\"action\":{\"type\":\"block\"}},"
                     @"{\"trigger\":{\"url-filter\":\"^wss?://\"},\"action\":{\"type\":\"block\"}},"
                     @"{\"trigger\":{\"url-filter\":\"^ftp://\"},\"action\":{\"type\":\"block\"}}]";
  [WKContentRuleListStore.defaultStore compileContentRuleListForIdentifier:@"VoiceFlowStageOfflineV1"
       encodedContentRuleList:rules completionHandler:^(WKContentRuleList* list, NSError* error) {
    if (!list) { [self fail:error.localizedDescription]; return; }
    [config.userContentController addContentRuleList:list];
    [config.userContentController addScriptMessageHandler:self name:@"voiceflow"];
    NSRect bounds = NSMakeRect(0, 0, 1360, 900);
    NSWindowStyleMask style = NSWindowStyleMaskBorderless;
    if (!self.checking) {
      const auto screen = NSScreen.mainScreen.visibleFrame;
      bounds.size = NSMakeSize(MIN(1440., NSWidth(screen)*.94), MIN(970., NSHeight(screen)*.91));
      style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
              NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
    }
    self.window = [[NSWindow alloc] initWithContentRect:bounds styleMask:style
                                                backing:NSBackingStoreBuffered defer:NO];
    self.window.delegate = self;
    self.window.releasedWhenClosed = NO;
    self.window.title = @"声流 Runtime";
    self.window.contentMinSize = NSMakeSize(780, 560);
    self.view = [[WKWebView alloc] initWithFrame:bounds configuration:config];
    self.view.navigationDelegate = self;
    self.view.UIDelegate = self;
    self.window.contentView = self.view;
    if (!self.checking) {
      [self.window center];
      [self.window makeKeyAndOrderFront:nil];
      [NSApp activate];
    }
    [self.view loadFileURL:self.page allowingReadAccessToURL:self.page];
  }];
}

- (BOOL)trustedPage:(NSURL*)url {
  return url.isFileURL && !url.host.length && !url.query &&
         [url.URLByResolvingSymlinksInPath.path isEqualToString:self.page.URLByResolvingSymlinksInPath.path];
}

- (void)webView:(WKWebView*)view decidePolicyForNavigationAction:(WKNavigationAction*)action
    decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
  NSURL* url = action.request.URL;
  BOOL allowed = action.targetFrame.isMainFrame ? [self trustedPage:url] :
      (action.targetFrame && [@[@"about:srcdoc", @"about:blank"] containsObject:url.absoluteString]);
  decisionHandler(allowed ? WKNavigationActionPolicyAllow : WKNavigationActionPolicyCancel);
}

- (WKWebView*)webView:(WKWebView*)webView createWebViewWithConfiguration:(WKWebViewConfiguration*)config
    forNavigationAction:(WKNavigationAction*)action windowFeatures:(WKWindowFeatures*)features {
  return nil;
}

- (void)webView:(WKWebView*)view requestMediaCapturePermissionForOrigin:(WKSecurityOrigin*)origin
    initiatedByFrame:(WKFrameInfo*)frame type:(WKMediaCaptureType)type
    decisionHandler:(void (^)(WKPermissionDecision))decide {
  decide(WKPermissionDecisionDeny);
}

- (void)webView:(WKWebView*)view didFailProvisionalNavigation:(WKNavigation*)nav withError:(NSError*)error {
  [self fail:error.localizedDescription];
}
- (void)webView:(WKWebView*)view didFailNavigation:(WKNavigation*)nav withError:(NSError*)error {
  [self fail:error.localizedDescription];
}
- (void)webViewWebContentProcessDidTerminate:(WKWebView*)view {
  if (_monitor) _monitor->stop=true;
  if (_load) _load->stop=true;
  if (_microphone) _microphone->store(true);
  [self fail:@"演示页面进程已退出。"];
}

- (void)webView:(WKWebView*)view didFinishNavigation:(WKNavigation*)nav {
  if (_monitor) _monitor->stop=true;
  if (_load) _load->stop=true;
  if (_microphone) _microphone->store(true);
  _initialized = [self trustedPage:view.URL];
  if (!_initialized) return;
  if (self.checkMonitor) {
    NSString* command=self.checkWebAudio
      ? @"document.getElementById('monitor-output').value='web';document.getElementById('monitor-start').click();true"
      : @"if(document.getElementById('monitor').hidden) throw Error('实时增强页没有打开');"
         "document.getElementById('monitor-start').click();true";
    [view evaluateJavaScript:command
        completionHandler:^(id, NSError* e){ if(e) [self fail:e.localizedDescription]; }];
    return;
  }
  if (self.checkElastic) {
    [view evaluateJavaScript:@"document.getElementById('tab-elastic').click();document.getElementById('elastic-run').click();"
        completionHandler:^(id, NSError* error) {
      if (error) [self fail:error.localizedDescription];
    }];
    return;
  }
  if (self.openMic || self.checkMic) {
    NSString* command = self.checkMic
        ? @"document.getElementById('tab-mic').click();document.getElementById('mic-start').click();"
        : @"document.getElementById('tab-mic').click();";
    [view evaluateJavaScript:command completionHandler:^(id, NSError* error) {
      if (error) [self fail:error.localizedDescription];
    }];
    return;
  }
  if (!self.checking) return;
  [view evaluateJavaScript:@"document.querySelector('#tab-live').click();"
                             "document.querySelector('#live-run').click();true"
      completionHandler:^(id value, NSError* error) {
    if (error || ![value boolValue]) [self fail:error.localizedDescription];
  }];
}

- (void)publish:(NSDictionary*)data {
  if (_closing || !_initialized) return;
  const bool final = ![data[@"type"] isEqual:@"progress"];
  [self.view callAsyncJavaScript:@"window.voiceflowLive(data);return document.body.dataset.liveState"
      arguments:@{@"data":data} inFrame:nil inContentWorld:WKContentWorld.pageWorld
      completionHandler:^(id state, NSError* error) {
    if (self->_closing) return;
    if (error) { [self fail:error.localizedDescription]; return; }
    if (!self.checking) return;
    if (!final) {
      self->_sawProgress |= [state isEqual:@"progress"];
      return;
    }
    if (![state isEqual:@"done"] || !self->_sawProgress || ![data[@"streams"] isEqual:@1] ||
        ![data[@"frames"] isEqual:@500] || ![data[@"background_completed"] isEqual:@30]) {
      [self fail:data[@"ok"] && [data[@"ok"] boolValue] ? @"实测结果未正确显示。" : data[@"message"]];
      return;
    }
    NSMutableDictionary* report = [data mutableCopy];
    report[@"webkit_checked"] = @YES;
    finishCheck(report);
  }];
}

// Only this app's trusted main frame can request a session. WebKit's
// getUserMedia and every embedded report remain denied.
- (void)micUpdate:(NSDictionary*)data {
  if (_closing || !_initialized) return;
  NSString* type = data[@"type"];
  const BOOL done = [type isEqual:@"done"];
  const BOOL terminal = done || [type isEqual:@"error"] || [type isEqual:@"cancelled"];
  NSString* script = @"window.voiceflowMic(data);return document.body.dataset.micState";
  if (self.checkMic && done) {
    script = @"window.voiceflowMic(data);"
      "const status=document.body.dataset.micState;"
      "if(status!=='done'||document.getElementById('mic-playback').hidden)throw Error('preview missing');"
      "const decoder=new OfflineAudioContext(1,1,16000);"
      "for(const src of [data.raw_wav,data.enhanced_wav]){"
        "const bytes=Uint8Array.from(atob(src.split(',')[1]),x=>x.charCodeAt(0));"
        "const pcm=await decoder.decodeAudioData(bytes.buffer);"
        "if(pcm.length!==24000||pcm.numberOfChannels!==1)throw Error('invalid preview');"
      "}"
      "document.getElementById('mic-clear').click();"
      "if(!document.getElementById('mic-playback').hidden)throw Error('preview retained');"
      "return status";
  }
  [self.view callAsyncJavaScript:script arguments:@{@"data":data} inFrame:nil
      inContentWorld:WKContentWorld.pageWorld completionHandler:^(id state,NSError* error) {
    if (self->_closing) return;
    if (error) {
      if (self->_microphone) self->_microphone->store(true);
      [self fail:@"麦克风界面更新失败，请重新启动应用。"];
      return;
    }
    if (!self.checkMic) return;
    if (!terminal) {
      self->_sawProgress |= [state isEqual:@"progress"] && [data[@"latency_ms"] count] > 0;
      return;
    }
    if (!done || !self->_sawProgress || ![state isEqual:@"done"] ||
        ![data[@"fixture"] boolValue] || [data[@"frames"] integerValue]!=150) {
      [self fail:data[@"message"] ?: @"麦克风演示自检失败"];
      return;
    }
    // Never print captured samples, waveform arrays or playback URLs.
    finishCheck(@{@"ok":@YES,@"fixture":@YES,@"webkit_checked":@YES,@"physical_input":@NO,
                  @"decoded_tracks":@2,@"frames":data[@"frames"],@"enhanced":data[@"enhanced"],
                  @"missing":data[@"missing"],@"p99_ms":data[@"p99_ms"]});
  }];
}

- (void)startMicWorker {
  auto token = _microphone;
  if (!token || token->load() || _closing) return;
  const bool fixture = self.checkMic;
  [self micUpdate:@{@"type":@"starting"}];
  dispatch_group_async(_worker, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), ^{
    @autoreleasepool {
      NSDictionary* report = VoiceFlowMicSession(*token,fixture,^(NSDictionary* chunk) {
        dispatch_async(dispatch_get_main_queue(), ^{
          if (token==self->_microphone && !token->load()) [self micUpdate:chunk];
        });
      });
      dispatch_async(dispatch_get_main_queue(), ^{
        if (token!=self->_microphone) return;
        self->_microphone.reset();
        [self micUpdate:report];
      });
    }
  });
}

- (void)startMicrophone {
  if (_microphone) return;
  if (_cancel || (self.checking && !self.checkMic)) {
    [self micUpdate:@{@"type":@"error",@"message":@"本机实测仍在运行，请先停止。"}];
    return;
  }
  auto token = _microphone = std::make_shared<std::atomic_bool>(false);
  // A fixture always bypasses both the physical device and the permission API.
  if (self.checkMic) { [self startMicWorker]; return; }
  const auto status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
  if (status==AVAuthorizationStatusAuthorized) { [self startMicWorker]; return; }
  NSString* denied = @"没有麦克风权限。请在系统设置 → 隐私与安全性 → 麦克风中允许声流 Runtime，再重新打开应用。";
  if (status!=AVAuthorizationStatusNotDetermined) {
    _microphone.reset();
    [self micUpdate:@{@"type":@"error",@"message":denied}];
    return;
  }
  _awaitingPermission = YES;
  [self micUpdate:@{@"type":@"permission"}];
  [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL granted) {
    dispatch_async(dispatch_get_main_queue(), ^{
      if (self->_closing || self->_microphone!=token) return;
      self->_awaitingPermission = NO;
      if (granted && !token->load()) { [self startMicWorker]; return; }
      self->_microphone.reset();
      [self micUpdate:@{@"type":@"error",@"message":denied}];
    });
  }];
}

- (void)stopMicrophone {
  if (!_microphone) return;
  _microphone->store(true);
  if (_awaitingPermission) {
    _awaitingPermission = NO;
    _microphone.reset();
    [self micUpdate:@{@"type":@"cancelled",@"message":@"已取消采集。"}];
  }
}

- (void)loadUpdate:(NSDictionary*)data {
  if (_closing || !_initialized) return;
  [self.view callAsyncJavaScript:@"window.voiceflowElastic(data); return document.body.dataset.elasticState"
      arguments:@{@"data":data} inFrame:nil inContentWorld:WKContentWorld.pageWorld
      completionHandler:^(id value,NSError* error) {
    if (self->_closing) return;
    if (error) { if (self->_load) self->_load->stop=true; [self fail:error.localizedDescription]; return; }
    if (!self.checkElastic) return;
    if ([data[@"type"] isEqual:@"progress"]) {
      self->_sawProgress |= [value isEqual:@"progress"];
      if (self.checkControls) {
        // Drive real DOM events, and advance only after the worker reports
        // the requested change. Shrink, then reuse previously sealed streams.
        NSString* command = nil;
        const int admitted = [data[@"admitted"] intValue];
        const int requested = [data[@"requested"] intValue];
        if (self->_controlStep==0) {
          command=@"document.getElementById('elastic-routing').value='1';"
                   "document.getElementById('elastic-routing').dispatchEvent(new Event('change'));"
                   "document.getElementById('elastic-target').value='48';"
                   "document.getElementById('elastic-manual').click();"
                   "document.getElementById('elastic-memory').click();"
                   "document.getElementById('elastic-pressure').click()";
        } else if (self->_controlStep==1 && requested==48 && admitted==32 && [data[@"pressure"] boolValue]) {
          command=@"document.getElementById('elastic-target').value='4';"
                   "document.getElementById('elastic-manual').click()";
        } else if (self->_controlStep==2 && requested==4 && admitted==4) {
          command=@"document.getElementById('elastic-target').value='16';"
                   "document.getElementById('elastic-manual').click()";
        } else if (self->_controlStep==3 && requested==16 && admitted==16) {
          command=@"document.getElementById('elastic-routing').value='0';"
                   "document.getElementById('elastic-routing').dispatchEvent(new Event('change'));"
                   "document.getElementById('elastic-auto').click()";
        }
        if (command) {
          ++self->_controlStep;
          [self.view evaluateJavaScript:command completionHandler:^(id, NSError* failure) {
            if (failure) [self fail:failure.localizedDescription];
          }];
        }
      }
    } else if (![data[@"type"] isEqual:@"starting"]) {
      if (![value isEqual:@"done"] || !self->_sawProgress ||
          [data[@"timeline"] count]!=200 || [data[@"peak_requested"] intValue]!=48) {
        [self fail:data[@"message"] ?: @"实测交互没有完成"];
        return;
      }
      auto* result=[NSMutableDictionary dictionaryWithDictionary:data];
      if (self.checkControls) {
        NSArray* paths=data[@"projection_routes"];
        if (paths.count!=4 || [paths[1] unsignedLongLongValue]+[paths[2] unsignedLongLongValue]+
            [paths[3] unsignedLongLongValue]==0 || ![data[@"projection_policy"] isEqual:@"auto"]) {
          [self fail:@"未观测到投影切换或自动选路没有恢复"];
          return;
        }
        if (self->_controlStep!=4 || [data[@"requested"] intValue]!=4 ||
            [data[@"background_due"] intValue]!=440) {
          [self fail:@"手动调节、后台加压或自动恢复未完成"];
          return;
        }
        result[@"controls_checked"]=@YES;
      }
      [result removeObjectForKey:@"timeline"];
      result[@"webkit_checked"]=@YES;
      finishCheck(result);
    }
  }];
}

- (void)beginLoad {
  if (_load || _cancel || _microphone || (self.checking && !self.checkElastic)) return;
  auto load = _load = std::make_shared<VoiceFlowLoad>();
  [self loadUpdate:@{@"type":@"starting"}];
  dispatch_group_async(_worker,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
    @autoreleasepool {
      NSDictionary* result=VoiceFlowElastic(*load,^(NSDictionary* data) {
        dispatch_async(dispatch_get_main_queue(),^{
          if (self->_load==load && !load->stop.load()) [self loadUpdate:data];
        });
      });
      dispatch_async(dispatch_get_main_queue(),^{
        if (self->_load!=load) return;
        self->_load.reset();
        [self loadUpdate:result];
      });
    }
  });
}

- (void)monitorUpdate:(NSDictionary*)data {
  if (_closing || !_initialized) return;
  [self.view callAsyncJavaScript:@"window.voiceflowMonitor(data); return document.body.dataset.monitorState"
      arguments:@{@"data":data} inFrame:nil inContentWorld:WKContentWorld.pageWorld
      completionHandler:^(id state,NSError* error) {
    if(self->_closing)return;
    if(error){if(self->_monitor)self->_monitor->stop=true;[self fail:error.localizedDescription];return;}
    if(!self.checkMonitor)return;
    if([data[@"type"] isEqual:@"starting"])return;
    if([data[@"type"] isEqual:@"progress"]){
      NSString* command=nil;
      const int n=[data[@"played"] intValue];
      if(self->_controlStep==0 && n>=50 &&
         ([data[@"cpu_frames"] unsignedLongLongValue] || [data[@"gpu_frames"] unsignedLongLongValue])){
        command=@"if(document.getElementById('monitor-path').textContent==='—') throw Error('未显示执行设备');"
                 "document.querySelector('#monitor-track [value=\"0\"]').click();"
                 "document.getElementById('monitor-db').value=-6;"
                 "document.getElementById('monitor-db').dispatchEvent(new Event('input'));";
      }else if(self->_controlStep==1 && n>=140 && [data[@"db"] intValue]==-6 &&
               [data[@"track"] intValue]==0){
        command=@"document.getElementById('monitor-mute').click();"
                 "document.querySelector('#monitor-track [value=\"2\"]').click();";
      }else if(self->_controlStep==2 && n>=230 && [data[@"mute"] boolValue] && [data[@"track"] intValue]==2){
        command=@"document.getElementById('monitor-mute').click();"
                 "document.querySelector('#monitor-track [value=\"1\"]').click();";
      }else if(self->_controlStep==3 && n>=1150 && ![data[@"mute"] boolValue] &&
               [data[@"track"] intValue]==1){
        command=@"document.getElementById('monitor-stop').click();";
      }
      if(command){
        ++self->_controlStep;
        [self.view evaluateJavaScript:command completionHandler:^(id,NSError* e){
          if(e)[self fail:e.localizedDescription];
        }];
      }
      return;
    }
    if(![state isEqual:@"done"] || self->_controlStep!=4 || ![data[@"ok"] boolValue] ||
       [data[@"track_mask"] intValue]!=7 || [data[@"observed"] intValue]<1150 ||
       [data[@"cpu_frames"] unsignedLongLongValue]+[data[@"gpu_frames"] unsignedLongLongValue]!=
       [data[@"observed"] unsignedLongLongValue] ||
       [data[@"played"] intValue]<1150 || [data[@"model_difference"] doubleValue]<=0 ||
       [data[@"selected_energy"] doubleValue]<=0 || [data[@"gain_changes"] intValue]<3 ||
       [data[@"underruns"] intValue] || ![data[@"muted_check"] boolValue]){
      NSMutableDictionary* failure=[data mutableCopy];
      [failure removeObjectForKey:@"waves"];
      failure[@"ok"]=@NO;failure[@"step"]=@(self->_controlStep);
      finishCheck(failure);
    }
    NSMutableDictionary* result=[data mutableCopy];
    [result removeObjectForKey:@"waves"];
    if(self.checkWebAudio){
      NSDictionary* web=self.webAudioStatus;
      result[@"web_audio"]=web?:@{};
      if(![web[@"muted"] boolValue] || [web[@"samples"] unsignedLongLongValue]<16000 ||
          [web[@"current_time"] doubleValue]<1.0 ||
          ![data[@"output_clock"] isEqual:@"web"])result[@"ok"]=@NO;
    }
    result[@"webkit_checked"]=@YES;
    finishCheck(result);
  }];
}

- (void)beginMonitor:(MonitorSettings)settings web:(BOOL)web {
  if(_monitor || _load || _microphone || _cancel || (self.checking && !self.checkMonitor))return;
  auto token=_monitor=std::make_shared<MonitorControls>();
  token->settings=settings.encode();
  token->web=web;
  if(self.renderDirectory)token->render_directory=self.renderDirectory.fileSystemRepresentation;
  const bool silent=self.checkMonitor;
  [self monitorUpdate:@{@"type":@"starting"}];
  dispatch_group_async(_worker,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
    @autoreleasepool {
      auto* result=VoiceFlowMonitor(*token,silent,^(NSDictionary* data){
        if([data[@"type"] isEqual:@"pcm"]){
          if(token->packets_in_flight.fetch_add(1)>=5){
            --token->packets_in_flight;
            ++token->packets_dropped;
            return;
          }
          dispatch_async(dispatch_get_main_queue(),^{
            if(self->_closing || self->_monitor!=token || token->stop.load()){
              --token->packets_in_flight;
              return;
            }
            [self.view callAsyncJavaScript:@"return window.voiceflowMonitorAudio(pcm,silentCheck)"
                  arguments:@{@"pcm":data[@"samples"],@"silentCheck":@(silent)} inFrame:nil
                  inContentWorld:WKContentWorld.pageWorld completionHandler:^(id value,NSError* error){
              --token->packets_in_flight;
              if(self->_monitor!=token || self->_closing)return;
              if(error){token->stop=true;[self fail:error.localizedDescription];return;}
              if(self.checkWebAudio && [value isKindOfClass:NSDictionary.class])self.webAudioStatus=value;
            }];
          });
          return;
        }
        dispatch_async(dispatch_get_main_queue(),^{
          if(self->_monitor==token && !token->stop.load())[self monitorUpdate:data];
        });
      });
      dispatch_async(dispatch_get_main_queue(),^{
        if(self->_monitor!=token)return;
        self->_monitor.reset();
        [self monitorUpdate:result];
      });
    }
  });
}

- (void)userContentController:(WKUserContentController*)controller
      didReceiveScriptMessage:(WKScriptMessage*)message {
  if (_closing || !_initialized || message.webView != self.view || !message.frameInfo.isMainFrame ||
      ![self trustedPage:message.frameInfo.request.URL] || ![self trustedPage:self.view.URL] ||
      ![message.name isEqual:@"voiceflow"] || ![message.body isKindOfClass:NSDictionary.class]) return;
  NSDictionary* body = message.body;
  if ([body[@"action"] isEqual:@"monitor_stop"]) {
    if(_monitor)_monitor->stop=true;
    return;
  }
  if ([body[@"action"] isEqual:@"monitor_start"] || [body[@"action"] isEqual:@"monitor_update"]) {
    MonitorSettings settings;
    if(!monitorSettings(body,settings))return;
    if([body[@"action"] isEqual:@"monitor_start"]){
      id web=body[@"web"];
      if(web && (![web isKindOfClass:NSNumber.class] ||
          CFGetTypeID((__bridge CFTypeRef)web)!=CFBooleanGetTypeID()))return;
      [self beginMonitor:settings web:[web boolValue]];
    }
    else if(_monitor)_monitor->settings=settings.encode();
    return;
  }
  if(_monitor)return;
  if ([body[@"action"] isEqual:@"elastic_start"]) { [self beginLoad]; return; }
  if (_load) {
    id count=body[@"streams"];
    id mode=body[@"mode"];
    if ([body[@"action"] isEqual:@"elastic_routing"] && [mode isKindOfClass:NSNumber.class] &&
        CFGetTypeID((__bridge CFTypeRef)mode)!=CFBooleanGetTypeID() &&
        [@[@0,@1] containsObject:mode]) _load->rotate=[mode boolValue];
    if ([body[@"action"] isEqual:@"elastic_stop"]) _load->stop=true;
    if ([body[@"action"] isEqual:@"elastic_memory"]) ++_load->memory_pressure;
    if ([body[@"action"] isEqual:@"elastic_pressure"]) ++_load->pressure;
    if ([body[@"action"] isEqual:@"elastic_load"] && [count isKindOfClass:NSNumber.class] &&
        CFGetTypeID((__bridge CFTypeRef)count)!=CFBooleanGetTypeID() &&
        [@[@0,@4,@8,@16,@32,@48] containsObject:count]) _load->requested=[count intValue];
    return;
  }
  if ([body[@"action"] isEqual:@"mic_start"]) { [self startMicrophone]; return; }
  if ([body[@"action"] isEqual:@"mic_stop"]) { [self stopMicrophone]; return; }
  if (_microphone) return;
  if ([body[@"action"] isEqual:@"cancel"]) {
    if (_cancel) _cancel->store(true);
    return;
  }
  if (_cancel || ![body[@"action"] isEqual:@"run"] || !validCount(body[@"streams"])) return;
  const int streams = [body[@"streams"] intValue];
  auto token = _cancel = std::make_shared<std::atomic_bool>(false);
  dispatch_group_async(_worker, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
    @autoreleasepool {
      NSDictionary* result = VoiceFlowLive(streams, *token, ^(NSDictionary* value) {
        dispatch_async(dispatch_get_main_queue(), ^{
          if (!token->load()) [self publish:value];
        });
      });
      dispatch_async(dispatch_get_main_queue(), ^{
        self->_cancel.reset();
        [self publish:result];
      });
    }
  });
}

- (void)shutdown {
  if (_closing) return;
  _closing = YES;
  if (_monitor) _monitor->stop=true;
  if (_load) _load->stop=true;
  [self stopMicrophone];
  if (_cancel) _cancel->store(true);
  [self.view.configuration.userContentController removeScriptMessageHandlerForName:@"voiceflow"];
  [self.view stopLoading];
  // Progress/result notifications are asynchronous, so the worker can always
  // leave without waiting for the UI. Its session destructors join all jobs.
  if (_worker) dispatch_group_wait(_worker, DISPATCH_TIME_FOREVER);
}
- (void)windowWillClose:(NSNotification*)note { [self shutdown]; }
- (void)applicationWillTerminate:(NSNotification*)note { [self shutdown]; }
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)app { return YES; }
@end

int main(int argc, char**) {
  @autoreleasepool {
    auto* args = NSProcessInfo.processInfo.arguments;
    if ([args containsObject:@"--record-elastic"]) {
      VoiceFlowLoad controls;
      controls.recovery_mode=[args containsObject:@"--recovery-fast"]?2:
          [args containsObject:@"--recovery-full"]?1:0;
      controls.fixed_workers=[args containsObject:@"--fixed-workers"];
      controls.inject_gap=[args containsObject:@"--inject-gap"];
      controls.rotate=[args containsObject:@"--rotate"];
      finishCheck(VoiceFlowElastic(controls,nil));
    }
    if ([args containsObject:@"--self-test"]) {
      const int n = argc == 3 ? [args.lastObject intValue] : 1;
      std::atomic_bool cancel{false};
      finishCheck(VoiceFlowLive(n, cancel, nil));
    }
    VoiceFlowStage* controller __attribute__((objc_precise_lifetime)) = [VoiceFlowStage new];
    controller.checkMic = [args containsObject:@"--check-mic"];
    controller.checkWebAudio = [args containsObject:@"--check-monitor-web"];
    controller.checkMonitor = [args containsObject:@"--check-monitor"] || controller.checkWebAudio;
    if([args containsObject:@"--check-monitor-render"]){
      if(argc!=3 || ![args[1] isEqual:@"--check-monitor-render"] || ![args[2] isAbsolutePath])
        finishCheck(@{@"ok":@NO,@"message":@"--check-monitor-render 需要全新的绝对输出目录。"});
      controller.checkMonitor=YES;
      controller.renderDirectory=args[2];
    }
    controller.checkControls = [args containsObject:@"--check-controls"];
    controller.checkElastic = controller.checkControls || [args containsObject:@"--check-elastic"];
    controller.checking = controller.checkMonitor || controller.checkElastic || controller.checkMic || [args containsObject:@"--check"];
    controller.openMic = !controller.checking && [args containsObject:@"--mic"];
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:controller.checking ? NSApplicationActivationPolicyProhibited :
                                                   NSApplicationActivationPolicyRegular];
    if (!controller.checking) {
      NSMenu* bar = [NSMenu new];
      NSMenuItem* app = [bar addItemWithTitle:@"" action:nil keyEquivalent:@""];
      app.submenu = [NSMenu new];
      [app.submenu addItemWithTitle:@"退出声流 Runtime" action:@selector(terminate:) keyEquivalent:@"q"];
      NSApp.mainMenu = bar;
    }
    NSApp.delegate = controller;
    [NSApp run];
    return 0;
  }
}
