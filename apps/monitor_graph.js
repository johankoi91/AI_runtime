// Single-stream, single-hop Hush graph. The caller owns the four Float32
// feature/output buffers. Construct once per Worker and reset between streams.
(() => {
  'use strict';
  const F = Float32Array;
  const f32 = Math.fround;

  // All matrix row lengths in this export are multiples of eight. Keep four
  // independent accumulators and round at the Float32 projection boundary.
  function rows(x, x0, w, w0, y, y0, m, n, relu) {
    const end = x0 + n;
    let p = w0;
    for (let j = 0; j < m; j++) {
      let a = 0, b = 0, c = 0, d = 0;
      for (let k = x0; k < end; k += 8, p += 8) {
        a += x[k] * w[p] + x[k + 4] * w[p + 4];
        b += x[k + 1] * w[p + 1] + x[k + 5] * w[p + 5];
        c += x[k + 2] * w[p + 2] + x[k + 6] * w[p + 6];
        d += x[k + 3] * w[p + 3] + x[k + 7] * w[p + 7];
      }
      const value = (a + b) + (c + d);
      y[y0 + j] = relu ? Math.max(0, value) : value;
    }
  }

  function project(x, layer, y, relu = true) {
    const {groups, n, m, w} = layer;
    for (let g = 0; g < groups; g++)
      rows(x, g * n, w, g * n * m, y, g * m, m, n, relu);
  }

  function gru(x, layer, old, next, wx, rh) {
    rows(x, 0, layer.w, 0, wx, 0, 768, 256, false);
    rows(old, 0, layer.r, 0, rh, 0, 768, 256, false);
    const bias = layer.b;
    for (let i = 0; i < 256; i++) {
      const z = f32(f32(f32(bias[i] + bias[768 + i]) + wx[i]) + rh[i]);
      const r = f32(f32(f32(bias[256 + i] + bias[1024 + i]) + wx[256 + i]) + rh[256 + i]);
      const update = f32(1 / (1 + Math.exp(-z)));
      const reset = f32(1 / (1 + Math.exp(-r)));
      // ONNX linear_before_reset=1 includes the recurrent bias inside the gate.
      const candidate = f32(Math.tanh(f32(f32(bias[512 + i] + wx[512 + i]) +
          reset * f32(rh[512 + i] + bias[1280 + i]))));
      next[i] = update * old[i] + f32(1 - update) * candidate;
    }
  }

  function swapAxes(x, y, width, channels) {
    for (let c = 0; c < channels; c++)
      for (let j = 0; j < width; j++)
        y[j * channels + c] = x[c * width + j];
  }

  // One row of a zero-padded width-three convolution. The front-end rows
  // represent successive times. The final ERB mask instead sums 16 channels.
  function convRow(x, offset, w, base, y, dest, width, count, bias, relu) {
    for (let j = 0; j < width; j++) {
      let sum = bias;
      for (let r = 0; r < count; r++) {
        const k = offset + r * width + j, p = base + r * 3;
        if (j) sum = f32(sum + x[k - 1] * w[p]);
        sum = f32(sum + x[k] * w[p + 1]);
        if (j + 1 < width) sum = f32(sum + x[k + 1] * w[p + 2]);
      }
      y[dest + j] = relu ? Math.max(0, sum) : sum;
    }
  }

  function causal(x, layer, y, channels, width) {
    for (let c = 0; c < 16; c++) {
      const offset = ((c * channels) >> 4) * 3 * width;
      convRow(x, offset, layer.w, c * 9, y, c * width, width, 3,
              layer.b ? layer.b[c] : 0, layer.b !== null);
    }
  }

  function pointwise(x, layer, y, width, out, residual = false) {
    const w = layer.w;
    for (let c = 0; c < out; c++) {
      const b = layer.b[c], p = c * 16;
      for (let j = 0; j < width; j++) {
        let sum = b;
        for (let k = 0, ix = j; k < 16; k++, ix += width)
          sum = f32(sum + x[ix] * w[p + k]);
        const i = c * width + j;
        y[i] = Math.max(0, sum) + (residual ? y[i] : 0);
      }
    }
  }

  // Depthwise 1x3 followed by 1x1 mixing. x and y may alias because every
  // input channel is fully consumed into scratch before pointwise begins.
  function separable(x, layer, scratch, y, width, stride, up = false) {
    const w = layer.depth, out = up ? width * 2 : width / stride;
    for (let c = 0; c < 16; c++) {
      const a = w[3*c], b = w[3*c + 1], d = w[3*c + 2];
      const src = c * width, dest = c * out;
      if (up) {
        for (let j = 0; j < width; j++) {
          const v = x[src + j];
          scratch[dest + 2*j] = b * v;
          scratch[dest + 2*j + 1] = f32(d * v) + (j + 1 < width ? a * x[src + j + 1] : 0);
        }
      } else {
        for (let j = 0; j < out; j++) {
          const i = j * stride;
          const left = i ? f32(a * x[src + i - 1]) : 0;
          scratch[dest + j] = f32(left + b * x[src + i]) + (i + 1 < width ? d * x[src + i + 1] : 0);
        }
      }
    }
    pointwise(scratch, layer.point, y, out, 16);
  }

  class MonitorGraph {
    constructor(weights) {
      const bind = (graph, node, slot, size) => {
        const key = graph + '.' + node + '.' + slot;
        const w = weights[key];
        if (!ArrayBuffer.isView(w) || w.length !== size || w.BYTES_PER_ELEMENT !== 4)
          throw new Error('Hush 权重缺失或形状不符 ' + key + '，需要 ' + size + ' 个 Float32');
        return w;
      };
      const conv = (graph, node, n, out) => ({
        w: bind(graph, node, 1, n), b: out ? bind(graph, node, 2, out) : null
      });
      const sep = (graph, node) => ({
        depth: bind(graph, node, 1, 48), point: conv(graph, node + 1, 256, 16)
      });
      const cell = (graph, node) => ({
        w: bind(graph, node, 1, 768 * 256), r: bind(graph, node, 2, 768 * 256),
        b: bind(graph, node, 3, 1536)
      });
      // ONNX Einsum stores [group,input,output]. Pack by output just once,
      // enabling contiguous dot products in the same loop as GRU projections.
      const dense = (graph, node, groups, n, m) => {
        const src = bind(graph, node, 1, groups * n * m), w = new F(src.length);
        for (let g = 0; g < groups; g++) {
          const base = g * n * m;
          for (let k = 0; k < n; k++)
            for (let j = 0; j < m; j++) w[base + j * n + k] = src[base + k * m + j];
        }
        return {groups, n, m, w};
      };
      this.first = conv('enc', 17, 144, 16);
      this.spec = conv('enc', 45, 144, 0);
      this.mix = conv('enc', 46, 256, 16);
      this.down = [sep('enc', 19), sep('enc', 22), sep('enc', 25)];
      this.specDown = sep('enc', 48);
      this.dfEmb = dense('enc', 74, 16, 32, 8);
      this.encIn = dense('enc', 108, 1, 128, 256);
      this.encOut = dense('enc', 146, 1, 256, 128);
      this.erbIn = dense('erb', 23, 1, 128, 256);
      this.erbOut = dense('erb', 61, 1, 256, 128);
      this.cells = [cell('enc', 128), cell('erb', 43), cell('df', 38),
                    cell('df', 45), cell('df', 52)];
      this.skips = [81, 87, 93, 99].map(i => conv('erb', i, 256, 16));
      this.up = [sep('erb', 84), sep('erb', 90), sep('erb', 96)];
      this.final = conv('erb', 102, 48, 1);
      this.dfIn = dense('df', 14, 8, 16, 32);
      this.dfSkip = conv('df', 56, 160, 10);
      this.dfOut = dense('df', 73, 1, 256, 640);

      this.e0 = new F(512);
      this.e1 = new F(256);
      this.e2 = new F(128);
      this.e3 = new F(128);
      this.c0 = new F(1024);
      this.a = new F(1024);
      this.b = new F(640);
      this.emb = new F(128);
      this.wx = new F(768);
      this.rh = new F(768);
      this.erbWindow = new F(96);
      this.specWindow = new F(384);
      this.old = Array.from({length: 5}, () => new F(256));
      this.next = Array.from({length: 5}, () => new F(256));
    }

    reset() {
      this.erbWindow.fill(0);
      this.specWindow.fill(0);
      for (let i = 0; i < 5; i++) {
        this.old[i].fill(0);
        this.next[i].fill(0);
      }
    }

    // NCHW spectral input is two contiguous 64-bin rows, real then imaginary.
    run(erb, spec, mask, coefs) {
      if (erb.length !== 32 || spec.length !== 128 || mask.length !== 32 || coefs.length !== 640)
        throw new RangeError('Hush 单步需要长度为 32、128、32、640 的数组');
      const a = this.a, b = this.b, old = this.old, next = this.next;
      const wx = this.wx, rh = this.rh, sw = this.specWindow;
      this.erbWindow.copyWithin(0, 32);
      this.erbWindow.set(erb, 64);
      sw.copyWithin(0, 64, 192);
      sw.copyWithin(192, 256, 384);
      for (let i = 0; i < 64; i++) {
        sw[128 + i] = spec[i];
        sw[320 + i] = spec[i + 64];
      }
      causal(this.erbWindow, this.first, this.e0, 1, 32);
      separable(this.e0, this.down[0], a, this.e1, 32, 2);
      separable(this.e1, this.down[1], a, this.e2, 16, 2);
      separable(this.e2, this.down[2], a, this.e3, 8, 1);
      causal(sw, this.spec, a, 2, 64);
      pointwise(a, this.mix, this.c0, 64, 16);
      separable(this.c0, this.specDown, b, a, 64, 2);
      swapAxes(a, b, 32, 16);
      project(b, this.dfEmb, a);
      swapAxes(this.e3, b, 8, 16);
      for (let j = 0; j < 128; j++) a[j] += b[j];
      project(a, this.encIn, b);
      gru(b, this.cells[0], old[0], next[0], wx, rh);
      project(next[0], this.encOut, this.emb);

      project(this.emb, this.erbIn, a);
      gru(a, this.cells[1], old[1], next[1], wx, rh);
      project(next[1], this.erbOut, a);
      swapAxes(a, b, 16, 8);
      pointwise(this.e3, this.skips[0], b, 8, 16, true);
      separable(b, this.up[0], a, b, 8, 1);
      pointwise(this.e2, this.skips[1], b, 8, 16, true);
      separable(b, this.up[1], a, b, 8, 2, true);
      pointwise(this.e1, this.skips[2], b, 16, 16, true);
      separable(b, this.up[2], a, b, 16, 2, true);
      pointwise(this.e0, this.skips[3], b, 32, 16, true);
      convRow(b, 0, this.final.w, 0, mask, 0, 32, 16, this.final.b[0], false);
      for (let j = 0; j < 32; j++) mask[j] = 1 / (1 + Math.exp(-mask[j]));

      project(this.emb, this.dfIn, a);
      gru(a, this.cells[2], old[2], next[2], wx, rh);
      gru(next[2], this.cells[3], old[3], next[3], wx, rh);
      gru(next[3], this.cells[4], old[4], next[4], wx, rh);
      project(next[4], this.dfOut, a, false);
      pointwise(this.c0, this.dfSkip, b, 64, 10);
      for (let bin = 0; bin < 64; bin++)
        for (let j = 0; j < 10; j++)
          coefs[bin * 10 + j] = f32(Math.tanh(a[bin * 10 + j])) + b[j * 64 + bin];
      this.old = next;
      this.next = old;
    }
  }
  globalThis.MonitorGraph = MonitorGraph;
})();
