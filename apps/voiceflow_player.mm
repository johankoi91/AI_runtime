// clang++ -std=c++17 -fobjc-arc -framework Cocoa -framework WebKit apps/voiceflow_player.mm -o VoiceFlow
// VoiceFlow [replay.html] | VoiceFlow --check [replay.html] [--screenshot replay.png]
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>

#include <cstdio>
#include <cstdlib>

namespace {
[[noreturn]] void printResult(NSDictionary *result) {
  NSData *bytes = [NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys error:nil];
  if (bytes) std::fwrite(bytes.bytes, 1, bytes.length, stdout);
  else std::fputs("{\"ok\":false,\"error\":\"invalid check result\"}", stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
  std::exit(bytes && [result[@"ok"] boolValue] ? 0 : 1);
}

NSURL *localURL(NSString *value) {
  if ([value containsString:@"://"]) {
    NSURL *url = [NSURL URLWithString:value];
    if (!url.isFileURL || (url.host.length && ![url.host isEqualToString:@"localhost"])) return nil;
    return url.URLByStandardizingPath;
  }
  return [NSURL fileURLWithPath:value.stringByExpandingTildeInPath].URLByStandardizingPath;
}

// Decode the embedded files with WebKit's offline audio decoder. Nothing is
// connected to an output device, and the check never requests capture access.
NSString *checkScript() {
  return [NSString stringWithUTF8String:R"JS(
    const at = id => document.getElementById(id);
    const require = (condition, message) => { if (!condition) throw new Error(message); };
    try {
      require(at('report') && !at('report').hidden && at('error')?.hidden, 'page initialization failed');
      const record = JSON.parse(at('record').textContent);
      const buttons = [...document.querySelectorAll('#tabs button')];
      const tracks = [...document.querySelectorAll('#tracks button')];
      require(buttons.length === 3 && tracks.length === Object.keys(record.audio).length && !at('play').disabled, 'controls missing');
      require(document.querySelectorAll('#compareBody tr').length === 3, 'comparison not initialized');
      const policies = [];
      for (const name of ['cpu', 'adaptive', 'overload']) {
        const button = buttons.find(node => node.dataset.run === name);
        require(button && !button.disabled, 'missing policy ' + name);
        button.click();
        const row = document.querySelector('#compareBody tr.selected');
        require(button.getAttribute('aria-pressed') === 'true' && row?.dataset.run === name,
                'policy switch failed for ' + name);
        policies.push(name);
      }
      const group = record.runs.find(r => r.name === 'overload');
      const cursor = at('cursor');
      const jump = at('event');
      require(group?.frames.length && !jump.disabled, 'no overload event available');
      cursor.value = '0';
      cursor.dispatchEvent(new Event('input', {bubbles:true}));
      jump.click();
      const frame = group.frames[Number(cursor.value)];
      require(frame && frame.status !== 'enhanced' && Number(at('index').textContent) === frame.i,
              'event navigation did not reach a fallback or missing frame');
      const rate = record.rate || 16000;
      const decoder = new OfflineAudioContext(1, 1, rate);
      const decoded = {};
      for (const key of Object.keys(record.audio)) {
        const button = tracks.find(node => node.parentElement.dataset.key === key);
        require(button && !button.disabled, 'missing audio selector ' + key);
        button.click();
        require(button.getAttribute('aria-pressed') === 'true' &&
                Number(cursor.value) === group.frames.indexOf(frame), 'track lost its position: ' + key);
        const audio = record.audio[key];
        require(/^data:audio\/(wav|x-wav);base64,/i.test(audio), 'invalid WAV source ' + key);
        const binary = atob(audio.slice(audio.indexOf(',') + 1));
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; ++i) bytes[i] = binary.charCodeAt(i);
        const buffer = await decoder.decodeAudioData(bytes.buffer);
        require(buffer.numberOfChannels === 1 && buffer.length > 0 &&
                (!record.samples || buffer.length === record.samples), 'decoded length mismatch: ' + key);
        decoded[key] = buffer.length;
      }
      await document.fonts.ready;
      const rect = at('latencyPlot').getBoundingClientRect();
      require(rect.width > 0 && rect.height > 0, 'timeline has no layout');
      return {ok:true, initialized:true, device:record.device, policies, decoded_samples:decoded,
              sample_rate:rate, event_frame:frame.i, event_status:frame.status,
              checks_shown:document.querySelectorAll('#tests .entry').length};
    } catch (error) {
      return {ok:false,error:String(error?.message || error)};
    }
  )JS"];
}
} // namespace

@interface VoiceFlowPlayer : NSObject <NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate>
@property(nonatomic, strong) NSURL *report;
@property(nonatomic, strong) NSURL *screenshot;
@property(nonatomic, strong) NSWindow *window;
@property(nonatomic, strong) WKWebView *view;
@property(nonatomic) BOOL checking;
@end

@implementation VoiceFlowPlayer
- (void)fail:(NSString *)message {
  if (self.checking) printResult(@{@"ok":@NO, @"error":message ?: @"unknown error"});
  NSAlert *alert = [NSAlert new];
  alert.messageText = @"无法打开声流回放";
  alert.informativeText = message ?: @"请检查本地报告文件。";
  [alert runModal];
  [NSApp terminate:nil];
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
  if (self.checking) {
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
      [self fail:@"WebKit check timed out after 30 seconds"];
    });
  }
  if (!self.report || ![NSFileManager.defaultManager isReadableFileAtPath:self.report.path]) {
    [self fail:@"未找到可读的 replay.html。可将报告放在应用的 Contents/Resources 中，或在命令行指定本地文件。"];
    return;
  }

  WKWebViewConfiguration *config = [WKWebViewConfiguration new];
  config.websiteDataStore = WKWebsiteDataStore.nonPersistentDataStore;
  config.preferences.javaScriptCanOpenWindowsAutomatically = NO;
  config.mediaTypesRequiringUserActionForPlayback = WKAudiovisualMediaTypeNone;
  config.allowsAirPlayForMediaPlayback = NO;
  // The generated report also applies a restrictive CSP. Block external
  // requests at the WebKit layer before allowing the first local navigation.
  NSString *rules = @"[{\"trigger\":{\"url-filter\":\"^https?://\"},\"action\":{\"type\":\"block\"}},"
                    @"{\"trigger\":{\"url-filter\":\"^wss?://\"},\"action\":{\"type\":\"block\"}}]";
  [WKContentRuleListStore.defaultStore compileContentRuleListForIdentifier:@"VoiceFlowOfflineV1"
       encodedContentRuleList:rules completionHandler:^(WKContentRuleList *list, NSError *error) {
    if (!list) { [self fail:error.localizedDescription ?: @"无法启用离线访问限制。"]; return; }
    [config.userContentController addContentRuleList:list];
    NSRect bounds = NSMakeRect(0, 0, 1440, 1000);
    NSWindowStyleMask style = NSWindowStyleMaskBorderless;
    if (!self.checking) {
      const NSRect screen = NSScreen.mainScreen.visibleFrame;
      bounds.size = NSMakeSize(MIN(1440., NSWidth(screen)*.94), MIN(1000., NSHeight(screen)*.90));
      style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
              NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
    }
    self.window = [[NSWindow alloc] initWithContentRect:bounds styleMask:style
                          backing:NSBackingStoreBuffered defer:NO];
    self.window.releasedWhenClosed = NO;
    self.window.title = @"声流 Runtime · 流式语音交付回放";
    self.view = [[WKWebView alloc] initWithFrame:bounds configuration:config];
    self.view.navigationDelegate = self;
    self.view.UIDelegate = self;
    self.window.contentView = self.view;
    if (!self.checking) {
      [self.window center];
      [self.window makeKeyAndOrderFront:nil];
      [NSApp activate];
    }
    [self.view loadFileURL:self.report allowingReadAccessToURL:self.report];
  }];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender { return YES; }

- (void)webView:(WKWebView *)view decidePolicyForNavigationAction:(WKNavigationAction *)action
    decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
  NSURL *url = action.request.URL;
  BOOL allowed = action.targetFrame.isMainFrame && url.isFileURL &&
                 [url.URLByResolvingSymlinksInPath.path isEqualToString:self.report.URLByResolvingSymlinksInPath.path] &&
                 (!url.host.length || [url.host isEqualToString:@"localhost"]);
  decisionHandler(allowed ? WKNavigationActionPolicyAllow : WKNavigationActionPolicyCancel);
  if (!allowed && self.checking) [self fail:@"The initial URL was not the bundled report."];
}

- (WKWebView *)webView:(WKWebView *)view createWebViewWithConfiguration:(WKWebViewConfiguration *)configuration
   forNavigationAction:(WKNavigationAction *)action windowFeatures:(WKWindowFeatures *)features {
  return nil;
}

- (void)webView:(WKWebView *)view requestMediaCapturePermissionForOrigin:(WKSecurityOrigin *)origin
    initiatedByFrame:(WKFrameInfo *)frame type:(WKMediaCaptureType)type
    decisionHandler:(void (^)(WKPermissionDecision))decisionHandler {
  decisionHandler(WKPermissionDecisionDeny);
}

- (void)webView:(WKWebView *)view didFailProvisionalNavigation:(WKNavigation *)nav withError:(NSError *)error {
  [self fail:error.localizedDescription];
}
- (void)webView:(WKWebView *)view didFailNavigation:(WKNavigation *)nav withError:(NSError *)error {
  [self fail:error.localizedDescription];
}
- (void)webViewWebContentProcessDidTerminate:(WKWebView *)view {
  [self fail:@"WebKit content process exited"];
}

- (void)webView:(WKWebView *)view didFinishNavigation:(WKNavigation *)nav {
  if (!self.checking) return;
  [view callAsyncJavaScript:checkScript() arguments:@{} inFrame:nil inContentWorld:WKContentWorld.pageWorld
      completionHandler:^(id value, NSError *error) {
    if (error || ![value isKindOfClass:NSDictionary.class]) {
      [self fail:error.localizedDescription ?: @"No check result returned by WebKit"];
      return;
    }
    NSMutableDictionary *result = [value mutableCopy];
    if (![result[@"ok"] boolValue] || !self.screenshot) printResult(result);
    WKSnapshotConfiguration *snapshot = [WKSnapshotConfiguration new];
    snapshot.snapshotWidth = @1440;
    [view takeSnapshotWithConfiguration:snapshot completionHandler:^(NSImage *image, NSError *failure) {
      if (!image) { [self fail:failure.localizedDescription ?: @"Snapshot unavailable"]; return; }
      NSBitmapImageRep *bitmap = [NSBitmapImageRep imageRepWithData:image.TIFFRepresentation];
      NSData *png = [bitmap representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
      NSError *writeError = nil;
      if (!png || ![png writeToURL:self.screenshot options:NSDataWritingAtomic error:&writeError]) {
        [self fail:writeError.localizedDescription ?: @"Unable to save PNG"];
        return;
      }
      result[@"screenshot"] = self.screenshot.path;
      printResult(result);
    }];
  }];
}
@end

int main(int argc, char **argv) {
  @autoreleasepool {
    VoiceFlowPlayer *controller __attribute__((objc_precise_lifetime)) = [VoiceFlowPlayer new];
    NSString *input = nil, *output = nil;
    NSArray<NSString *> *args = NSProcessInfo.processInfo.arguments;
    for (NSUInteger i=1; i<args.count; ++i) {
      NSString *arg = args[i];
      if ([arg isEqualToString:@"--check"]) controller.checking = YES;
      else if ([arg isEqualToString:@"--screenshot"] && i+1<args.count) output = args[++i];
      else if ([arg hasPrefix:@"-psn_"]) continue;
      else if (![arg hasPrefix:@"-"] && !input) input = arg;
      else printResult(@{@"ok":@NO,@"error":@"Usage: VoiceFlow [--check] [replay.html] [--screenshot replay.png]"});
    }
    controller.report = [(input ? localURL(input) : [NSBundle.mainBundle URLForResource:@"replay" withExtension:@"html"]) URLByResolvingSymlinksInPath];
    if (output) {
      controller.screenshot = localURL(output);
      if (!controller.checking || ![controller.screenshot.pathExtension.lowercaseString isEqualToString:@"png"] ||
          [controller.screenshot.path isEqualToString:controller.report.path]) {
        printResult(@{@"ok":@NO,@"error":@"--screenshot requires --check and a local .png output path"});
      }
    }
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:controller.checking ? NSApplicationActivationPolicyProhibited :
                                                    NSApplicationActivationPolicyRegular];
    if (!controller.checking) {
      NSMenu *bar = [NSMenu new];
      NSMenuItem *menu = [bar addItemWithTitle:@"" action:nil keyEquivalent:@""];
      menu.submenu = [NSMenu new];
      [menu.submenu addItemWithTitle:@"退出声流 Runtime" action:@selector(terminate:) keyEquivalent:@"q"];
      NSApp.mainMenu = bar;
    }
    NSApp.delegate = controller;
    [NSApp run];
  }
  return 0;
}
