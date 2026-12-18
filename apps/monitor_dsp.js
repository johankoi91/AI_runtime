// One persistent instance per 16 kHz mono stream. The model consumes the
// current analysis window and emits a block aligned with the preceding hop.
(() => {
  'use strict';
  const F = Float32Array, f = Math.fround;
  const HOP = 160, N = 320, BINS = 161, ERB = 32, DF = 64, TAPS = 5;
  const TAU = f(2 * Math.PI), HALF_PI = f(Math.PI / 2);
  const SCALE = f(2 * HOP / (N * N));
  // exp(-160 / 16000 / 1 s), rounded to three decimals by HushFrontend.
  const ALPHA = f(.99), UPDATE = f(1 - ALPHA);
  let tables;

  function prepare() {
    if (tables) return tables;
    const window = new F(N), analysis = new F(BINS * N * 2), synthesis = new F(N * N * 2);
    for (let t = 0; t < N; ++t) {
      const s = f(Math.sin(f(f(HALF_PI * (t + .5)) / HOP)));
      window[t] = Math.sin(f(f(HALF_PI * s) * s));
      // Preserve the different multiplication orders of the native DFTs.
      for (let k = 0; k < BINS; ++k) {
        const angle = f(f(TAU * (t * k)) / N), i = 2 * (k * N + t);
        analysis[i] = Math.cos(angle);
        analysis[i + 1] = Math.sin(angle);
      }
      for (let k = 0; k < N; ++k) {
        const angle = f(f(f(TAU * k) * t) / N), i = 2 * (t * N + k);
        synthesis[i] = Math.cos(angle);
        synthesis[i + 1] = Math.sin(angle);
      }
    }
    // The minimum band width borrows bins from subsequent bands. The last
    // band also includes the Nyquist bin. Edges are exclusive upper bounds.
    const edges = new Uint16Array(ERB);
    const a = f(9.265), b = f(f(24.7) * a);
    const step = f(f(a * f(Math.log1p(f(8000 / b)))) / ERB);
    let previous = 0;
    for (let i = 1; i < ERB; ++i) {
      const hz = f(b * f(f(Math.exp(f(f(i * step) / a))) - 1));
      previous = Math.max(previous + 2, Math.round(f(hz / 50)));
      edges[i - 1] = previous;
    }
    edges[ERB - 1] = BINS;
    return tables = {window, analysis, synthesis, edges};
  }

  class MonitorDSP {
    constructor(weights) {
      this.graph = new globalThis.MonitorGraph(weights);
      this.tables = prepare();
      this.previous = new F(HOP);
      this.overlap = new F(HOP);
      this.windowed = new F(N);
      this.spectrum = new F(BINS * 2);
      this.filtered = new F(N * 2);
      this.history = new F((TAPS - 1) * DF * 2);
      this.currentLow = this.spectrum.subarray(0, DF * 2);
      this.erbState = new F(ERB);
      this.dfState = new F(DF);
      this.erb = new F(ERB);
      this.spec = new F(DF * 2);
      this.mask = new F(ERB);
      this.coefs = new F(DF * TAPS * 2);
      this.reset();
    }

    reset() {
      this.graph.reset();
      this.previous.fill(0);
      this.overlap.fill(0);
      this.history.fill(0);
      for (let i = 0; i < ERB; ++i)
        this.erbState[i] = -60 - f(30 * i / (ERB - 1));
      for (let i = 0; i < DF; ++i)
        this.dfState[i] = f(.001) - f(f(f(.0009) * i) / (DF - 1));
    }

    analyze(input) {
      const {window, analysis} = this.tables;
      const x = this.windowed, z = this.spectrum;
      for (let i = 0; i < HOP; ++i) {
        x[i] = this.previous[i] * window[i];
        x[HOP + i] = input[i] * window[HOP + i];
      }
      this.previous.set(input);
      let p = 0;
      for (let k = 0; k < BINS; ++k) {
        let re = 0, im = 0;
        for (let t = 0; t < N; ++t, p += 2) {
          re = f(re + x[t] * analysis[p]);
          im = f(im - x[t] * analysis[p + 1]);
        }
        z[2 * k] = re * SCALE;
        z[2 * k + 1] = im * SCALE;
      }
    }

    features() {
      const {spectrum:z, erbState, dfState, erb, spec} = this;
      const edges = this.tables.edges;
      let bin = 0;
      for (let band = 0; band < ERB; ++band) {
        const end = edges[band], width = end - bin;
        let power = 0;
        for (; bin < end; ++bin) {
          const re = z[2 * bin], im = z[2 * bin + 1];
          power = f(power + f(re * re + f(im * im)));
        }
        const db = f(10 * f(Math.log10(f(f(power / width) + f(1e-10)))));
        erbState[band] = db * UPDATE + f(erbState[band] * ALPHA);
        erb[band] = f(db - erbState[band]) / 40;
      }
      for (let k = 0; k < DF; ++k) {
        const re = z[2 * k], im = z[2 * k + 1];
        const amplitude = f(Math.sqrt(f(re * re + f(im * im))));
        dfState[k] = amplitude * UPDATE + f(dfState[k] * ALPHA);
        const gain = f(1 / f(Math.sqrt(Math.max(dfState[k], f(1e-12)))));
        spec[k] = re * gain;
        spec[DF + k] = im * gain;
      }
    }

    filter() {
      const {spectrum:z, filtered:y, history, coefs, mask} = this;
      // The low bins use five complex taps, oldest first. Save the original
      // low spectrum in history only after the current output is complete.
      for (let k = 0; k < DF; ++k) {
        let re = 0, im = 0;
        for (let tap = 0; tap < TAPS; ++tap) {
          const now = tap === TAPS - 1, source = now ? z : history;
          const j = 2 * (k + (now ? 0 : tap * DF)), c = 2 * (k * TAPS + tap);
          const x = source[j], v = source[j + 1], a = coefs[c], b = coefs[c + 1];
          re = f(re + f(x * a - f(v * b)));
          im = f(im + f(v * a + f(x * b)));
        }
        y[2 * k] = re;
        y[2 * k + 1] = im;
      }
      history.copyWithin(0, 2 * DF);
      history.set(this.currentLow, (TAPS - 2) * 2 * DF);
      // ERB projection has exactly one nonzero entry per high bin.
      let k = DF;
      for (let band = 0; band < ERB; ++band) {
        for (; k < this.tables.edges[band]; ++k) {
          y[2 * k] = z[2 * k] * mask[band];
          y[2 * k + 1] = z[2 * k + 1] * mask[band];
        }
      }
      for (let k = BINS; k < N; ++k) {
        y[2 * k] = y[2 * (N - k)];
        y[2 * k + 1] = -y[2 * (N - k) + 1];
      }
    }

    synthesize() {
      const {synthesis, window} = this.tables;
      const y = this.filtered, out = new F(HOP);
      let p = 0;
      for (let t = 0; t < N; ++t) {
        let sum = 0;
        for (let k = 0; k < N * 2; k += 2, p += 2)
          sum = f(sum + f(y[k] * synthesis[p] - f(y[k + 1] * synthesis[p + 1])));
        const v = f(sum * window[t]);
        if (t < HOP) out[t] = v + this.overlap[t];
        else this.overlap[t - HOP] = v;
      }
      return out;
    }

    process(input160) {
      if (!input160 || input160.length !== HOP) throw new RangeError('Hush expects 160 mono samples');
      this.analyze(input160);
      this.features();
      this.graph.run(this.erb, this.spec, this.mask, this.coefs);
      this.filter();
      return this.synthesize();
    }
  }

  class MonitorGuard {
    constructor() { this.reset(); }
    reset() { this.peak = this.mix = 0; }
    apply(dry, wet) {
      if (dry.length !== HOP || wet.length !== HOP) throw new RangeError('Expected two aligned hops');
      let power = 0, residual = 0;
      for (let i = 0; i < HOP; ++i) {
        const d = wet[i] - dry[i];
        power += dry[i] * dry[i];
        residual += d * d;
      }
      const rms = f(Math.sqrt(power / HOP));
      this.peak = Math.max(f(this.peak * f(.995)), rms);
      const ratio = f(rms / Math.max(this.peak, f(1e-6)));
      const quiet = Math.max(0, Math.min(1, f(f(f(.16) - ratio) / f(.10))));
      const limit = f(f(.035) + f(.80) * quiet);
      const change = f(Math.sqrt(residual / (power + 1e-14)));
      const target = Math.min(f(.90), f(limit / Math.max(change, f(1e-6))));
      const end = target < this.mix ? target : f(this.mix + f(.45) * f(target - this.mix));
      const start = Math.min(this.mix, target);
      for (let i = 0; i < HOP; ++i) {
        const blend = f(start + f(f(f(end - start) * (i + 1)) / HOP));
        wet[i] = dry[i] + blend * f(wet[i] - dry[i]);
      }
      this.mix = end;
    }
  }

  globalThis.MonitorDSP = MonitorDSP;
  globalThis.MonitorGuard = MonitorGuard;
})();
