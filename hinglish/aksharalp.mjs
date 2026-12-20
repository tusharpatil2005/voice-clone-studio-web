/*!
 * BhashaCore JS runtime — romanized Hindi / Hinglish -> Devanagari, fully offline (browser, Web Worker, Node >= 18).
 * Zero dependencies. Pure-JS port of the reference Python runtime (bhc/translit2.py, bhc/xlit_q.py, bhc/lexlm.py,
 * bhc/lextrie.py, bhc/lid.py, bhc/hinglish.py) over the exported asset formats:
 *   xlit.q4 | xlit.q8 | xlit.int8   char Transformer (pre-LN enc/dec), 4/8-bit grouped or per-row INT8 weights
 *   lex.bin                         Devanagari lexicon (LX4 alphabetical front-coded + 4-bit bands, or v2 bucketed)
 *   lm.bin                          pruned backoff word-bigram LM (varint CSR + 4-bit codebooks)
 *   params.json                     decoding params + reranker (linear w or MLP w1/b1/w2/b2; mu / sd)
 *   lid.int8                        char-CNN + BiGRU token / sentence language ID (optional)
 *   loan.tsv, natural_hi.tsv        Hinglish loanword lexicon, Natural-Hindi glossary (optional)
 * Bundle layout: a small CORE (model + params.json) that works standalone, plus an optional dictionary pack in
 * dict/ (lex.bin + lm.bin + params.json overriding the core params), fetched on first use, cached with the Cache API
 * when available, and attached with engine.loadDict(); if it cannot be fetched the engine stays in core-only mode.
 *
 * AksharaLP by Sourojit Dhua — https://huggingface.co/sourojitdotcom/AksharaLP-1M-v2
 * Copyright 2026 Sourojit Dhua. Licensed under the Apache License, Version 2.0; commercial use permitted.
 * Attribution required (Apache-2.0 §4(d)): keep this notice and the NOTICE file in redistributions and derivatives:
 *   "Transliteration by AksharaLP (Sourojit Dhua) — https://huggingface.co/sourojitdotcom/AksharaLP-1M-v2"
 */

// ------------------------------------------------------------------ vocab
const PAD = 0, BOS = 1, EOS = 2, UNK = 3, MAXLEN = 32, V = 132;
const NEG = -Infinity;
const encSrc = (w) => {
  const s = w.toLowerCase().slice(0, MAXLEN - 1), ids = [];
  for (const c of s) { const k = c.charCodeAt(0); ids.push(c.length === 1 && k >= 97 && k <= 122 ? k - 97 + 4 : UNK); }
  ids.push(EOS); return ids;
};
const t2i = (ch) => { const k = ch.codePointAt(0); return k >= 0x900 && k < 0x980 ? k - 0x900 + 4 : -1; };
const encTgt = (w) => { const ids = []; for (const c of [...w].slice(0, MAXLEN - 2)) { const i = t2i(c); ids.push(i < 0 ? UNK : i); } ids.push(EOS); return ids; };
const decTgt = (ids) => { let s = ""; for (const i of ids) if (i > UNK) s += String.fromCharCode(0x900 + i - 4); return s; };

// ------------------------------------------------------------------ binary helpers
function f16(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * f * 5.960464477539063e-8;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * Math.pow(2, e - 15);
}
function readHeader(buf) {
  const u8 = new Uint8Array(buf), dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const n = dv.getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(u8.subarray(4, 4 + n)));
  const data = u8.subarray(4 + n);
  return { meta, data, dv: new DataView(data.buffer, data.byteOffset, data.byteLength) };
}
const prod = (a) => a.reduce((x, y) => x * y, 1);
const f16arr = (dv, off, n) => { const o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = f16(dv.getUint16(off + 2 * i, true)); return o; };

/** Parse xlit.int8 / xlit.q4 / xlit.q8 / lid.int8 into {cfg, extra, T: {name: {shape, data: Float32Array}}}. */
export function parseWeights(buf) {
  const { meta, data, dv } = readHeader(buf); const T = {};
  for (const t of meta.tensors) {
    const [k, shape, kind, off] = t; const cnt = prod(shape); let w;
    if (kind === "f16") w = f16arr(dv, off, cnt);
    else if (kind === "i8") {                                   // per-row symmetric INT8 (+ fp16 row scale)
      const r = shape[0], c = cnt / r, sc = f16arr(dv, off + cnt, r); w = new Float32Array(cnt);
      for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) { const q = (data[off + i * c + j] << 24) >> 24; w[i * c + j] = q * sc[i]; }
    } else {                                                    // q4 / q8: group-wise symmetric (G inputs per fp16 scale)
      const bits = kind.length > 1 ? parseInt(kind.slice(1)) : meta.bits, G = meta.G, ln = t[4];
      const [r, c] = shape, ng = Math.ceil(c / G), sc = f16arr(dv, off + ln, r * ng); w = new Float32Array(cnt);
      for (let i = 0; i < cnt; i++) {
        let q;
        if (bits === 4) { const b = data[off + (i >> 1)]; q = ((i & 1) ? (b & 15) : (b >> 4)) - 8; }
        else q = (data[off + i] << 24) >> 24;
        const row = (i / c) | 0, col = i - row * c; w[i] = q * sc[row * ng + ((col / G) | 0)];
      }
    }
    T[k] = { shape, data: w };
  }
  return { cfg: meta.cfg, extra: meta.extra || {}, T };
}

// ------------------------------------------------------------------ math kernels
function linear(x, xo, W, b, out, oo, nin, nout) {           // out[oo..] = W x + b ; W row-major [nout, nin]
  for (let o = 0; o < nout; o++) {
    let s = b ? b[o] : 0; const r = o * nin;
    for (let i = 0; i < nin; i++) s += W[r + i] * x[xo + i];
    out[oo + o] = s;
  }
}
function layerNorm(x, xo, g, b, out, oo, d) {
  let m = 0; for (let i = 0; i < d; i++) m += x[xo + i]; m /= d;
  let v = 0; for (let i = 0; i < d; i++) { const t = x[xo + i] - m; v += t * t; } v /= d;
  const r = 1 / Math.sqrt(v + 1e-5);
  for (let i = 0; i < d; i++) out[oo + i] = (x[xo + i] - m) * r * g[i] + b[i];
}
function erf(x) {                                              // |err| < 1.2e-7 (Numerical Recipes erfc)
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
    t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - r : r - 1;
}
const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));
const sigmoid = (x) => 1 / (1 + Math.exp(-x));

// ------------------------------------------------------------------ char Transformer
export class XlitModel {
  constructor(w) {
    const c = w.cfg; this.d = c.d; this.h = c.h; this.dk = c.d / c.h; this.ff = c.ff; this.ne = c.enc; this.nd = c.dec;
    const g = (k) => { const t = w.T[k]; if (!t) throw new Error("missing tensor " + k); return t.data; };
    this.semb = g("semb.weight"); this.temb = g("temb.weight"); this.spos = g("spos.weight"); this.tpos = g("tpos.weight");
    const att = (p) => ({ q: g(p + ".q.weight"), qb: g(p + ".q.bias"), kv: g(p + ".kv.weight"), kvb: g(p + ".kv.bias"), o: g(p + ".o.weight"), ob: g(p + ".o.bias") });
    const ln = (p) => ({ g: g(p + ".weight"), b: g(p + ".bias") });
    const ffn = (p) => ({ w1: g(p + ".ff.0.weight"), b1: g(p + ".ff.0.bias"), w2: g(p + ".ff.2.weight"), b2: g(p + ".ff.2.bias") });
    this.enc = []; for (let i = 0; i < c.enc; i++) { const p = "enc." + i; this.enc.push({ n1: ln(p + ".n1"), att: att(p + ".att"), n2: ln(p + ".n2"), ff: ffn(p) }); }
    this.dec = []; for (let i = 0; i < c.dec; i++) { const p = "dec." + i; this.dec.push({ n1: ln(p + ".n1"), sa: att(p + ".sa"), n2: ln(p + ".n2"), ca: att(p + ".ca"), n3: ln(p + ".n3"), ff: ffn(p) }); }
    this.en = ln("en"); this.dn = ln("dn"); this.scale = Math.sqrt(c.d);
    this.nParams = Object.values(w.T).reduce((a, t) => a + t.data.length, 0);
    const d = this.d; this._y = new Float32Array(d); this._a = new Float32Array(d); this._f = new Float32Array(this.ff); this._q = new Float32Array(d); this._kv = new Float32Array(2 * d);
    this._sc = new Float64Array(MAXLEN);
  }
  _ffn(L, x, xo, n) { // x[xo] += FF(LN(x))
    const d = this.d, y = this._y, f = this._f, a = this._a;
    layerNorm(x, xo, n.g, n.b, y, 0, d); linear(y, 0, L.w1, L.b1, f, 0, d, this.ff);
    for (let i = 0; i < this.ff; i++) f[i] = gelu(f[i]);
    linear(f, 0, L.w2, L.b2, a, 0, this.ff, d); for (let i = 0; i < d; i++) x[xo + i] += a[i];
  }
  /** attention of one query q (len d) over K/V rows (stride 2d in kvbuf: K at +0, V at +d) -> out (len d) */
  _attend(q, kvbuf, kvo, n, out) {
    const { h, dk, d } = this, sc = n <= MAXLEN ? this._sc : new Float64Array(n), inv = 1 / Math.sqrt(dk);
    for (let hh = 0; hh < h; hh++) {
      let mx = -Infinity;
      for (let j = 0; j < n; j++) { let s = 0; const ko = kvo + j * 2 * d + hh * dk; for (let i = 0; i < dk; i++) s += q[hh * dk + i] * kvbuf[ko + i]; s *= inv; sc[j] = s; if (s > mx) mx = s; }
      let z = 0; for (let j = 0; j < n; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
      for (let i = 0; i < dk; i++) { let s = 0; for (let j = 0; j < n; j++) s += sc[j] * kvbuf[kvo + j * 2 * d + d + hh * dk + i]; out[hh * dk + i] = s / z; }
    }
  }
  /** encode one word -> {S, cross: per decoder layer K/V of memory (Float32Array S*2d)} */
  encode(ids) {
    const d = this.d, S = ids.length, x = new Float32Array(S * d), y = new Float32Array(S * d), kv = new Float32Array(S * 2 * d), att = new Float32Array(d), o = this._a;
    for (let t = 0; t < S; t++) for (let i = 0; i < d; i++) x[t * d + i] = this.semb[ids[t] * d + i] * this.scale + this.spos[t * d + i];
    for (const L of this.enc) {
      for (let t = 0; t < S; t++) { layerNorm(x, t * d, L.n1.g, L.n1.b, y, t * d, d); linear(y, t * d, L.att.kv, L.att.kvb, kv, t * 2 * d, d, 2 * d); }
      const nx = new Float32Array(x);
      for (let t = 0; t < S; t++) {
        linear(y, t * d, L.att.q, L.att.qb, this._q, 0, d, d); this._attend(this._q, kv, 0, S, att);
        linear(att, 0, L.att.o, L.att.ob, o, 0, d, d); for (let i = 0; i < d; i++) nx[t * d + i] += o[i];
      }
      for (let t = 0; t < S; t++) this._ffn(L.ff, nx, t * d, L.n2);
      x.set(nx);
    }
    const mem = new Float32Array(S * d); for (let t = 0; t < S; t++) layerNorm(x, t * d, this.en.g, this.en.b, mem, t * d, d);
    const cross = this.dec.map((L) => { const c = new Float32Array(S * 2 * d); for (let t = 0; t < S; t++) linear(mem, t * d, L.ca.kv, L.ca.kvb, c, t * 2 * d, d, 2 * d); return c; });
    return { S, cross };
  }
  newCache(K) { const d = this.d; return this.dec.map(() => new Float32Array(K * MAXLEN * 2 * d)); }
  /** one decoder step for beam rows `rows` (indices into cache) with tokens tok[row] at position t -> logprobs[row] (Float64Array V) */
  step(enc, cache, rows, tok, t, out) {
    const d = this.d, x = new Float32Array(d), y = this._y, att = new Float32Array(d), o = this._a;
    for (const r of rows) {
      for (let i = 0; i < d; i++) x[i] = this.temb[tok[r] * d + i] * this.scale + this.tpos[t * d + i];
      for (let l = 0; l < this.nd; l++) {
        const L = this.dec[l], C = cache[l], base = r * MAXLEN * 2 * d;
        layerNorm(x, 0, L.n1.g, L.n1.b, y, 0, d);
        linear(y, 0, L.sa.kv, L.sa.kvb, C, base + t * 2 * d, d, 2 * d);
        linear(y, 0, L.sa.q, L.sa.qb, this._q, 0, d, d); this._attend(this._q, C, base, t + 1, att);
        linear(att, 0, L.sa.o, L.sa.ob, o, 0, d, d); for (let i = 0; i < d; i++) x[i] += o[i];
        layerNorm(x, 0, L.n2.g, L.n2.b, y, 0, d);
        linear(y, 0, L.ca.q, L.ca.qb, this._q, 0, d, d); this._attend(this._q, enc.cross[l], 0, enc.S, att);
        linear(att, 0, L.ca.o, L.ca.ob, o, 0, d, d); for (let i = 0; i < d; i++) x[i] += o[i];
        this._ffn(L.ff, x, 0, L.n3);
      }
      layerNorm(x, 0, this.dn.g, this.dn.b, y, 0, d);
      const lp = out[r]; let mx = -Infinity;
      for (let v = 0; v < V; v++) { let s = 0; for (let i = 0; i < d; i++) s += y[i] * this.temb[v * d + i]; lp[v] = s; if (s > mx) mx = s; }
      let z = 0; for (let v = 0; v < V; v++) z += Math.exp(lp[v] - mx); const lz = mx + Math.log(z);
      for (let v = 0; v < V; v++) lp[v] -= lz;
    }
  }
  /** beam search for one word (identical procedure to bhc.xlit_model.beam_search_fast for one batch row) */
  beam(enc, S, { beam: K = 8, nbest = 8, trie = null } = {}) {
    const d = this.d, cache = this.newCache(K), out = Array.from({ length: K }, () => new Float64Array(V));
    let score = new Array(K).fill(NEG); score[0] = 0; let tok = new Array(K).fill(BOS); let hist = Array.from({ length: K }, () => []);
    let nodes = trie ? new Array(K).fill(0) : null; const done = []; const L = Math.min(MAXLEN - 1, S + 8);
    const tmp = new Float32Array(MAXLEN * 2 * d);
    for (let t = 0; t < L; t++) {
      const rows = []; for (let k = 0; k < K; k++) if (score[k] > NEG) rows.push(k);
      this.step(enc, cache, rows, tok, t, out);
      const cand = [];                                          // (total, beam, v)
      for (const k of rows) {
        const lp = out[k]; let allow = null;
        if (trie) { const n = nodes[k]; if (n === null) continue; allow = trie.allowed(n); }
        if (allow) { for (const v of allow) if (v !== PAD && v !== BOS && v !== UNK) cand.push([score[k] + lp[v], k, v]); }
        else { cand.push([score[k] + lp[EOS], k, EOS]); for (let v = 4; v < V; v++) cand.push([score[k] + lp[v], k, v]); }
      }
      cand.sort((a, b) => b[0] - a[0] || (a[1] * V + a[2]) - (b[1] * V + b[2]));
      const top = cand.slice(0, 2 * K);
      const ns = new Array(K).fill(NEG), nt = new Array(K).fill(EOS), par = new Array(K).fill(0), nn = trie ? new Array(K).fill(null) : null;
      let j = 0;
      for (const [sc, b, v] of top) {
        if (!(sc > NEG)) continue;
        if (v === EOS) { if (done.length < nbest) done.push([decTgt(hist[b]), sc]); continue; }
        if (j < K) { ns[j] = sc; nt[j] = v; par[j] = b; if (trie) nn[j] = trie.child(nodes[b], v); j++; }
      }
      let alive = true;
      if (done.length >= nbest && (j === 0 || ns[0] < Math.min(...done.map((x) => x[1])))) alive = false;
      else if (!j) alive = false;
      if (!alive) break;
      for (const C of cache) {                                   // reorder self-attention caches by parent beam
        const n = (t + 1) * 2 * d, olds = [];
        for (let k = 0; k < j; k++) { const src = par[k] * MAXLEN * 2 * d; olds.push(C.slice(src, src + n)); }
        for (let k = 0; k < j; k++) C.set(olds[k], k * MAXLEN * 2 * d);
      }
      hist = Array.from({ length: K }, (_, k) => (k < j ? hist[par[k]].concat([nt[k]]) : []));
      score = ns; tok = nt; nodes = nn;
    }
    const best = new Map();
    for (const [s, sc] of done) if (!best.has(s) || sc > best.get(s)) best.set(s, sc);
    return [...best.entries()].sort((a, b) => b[1] - a[1]).slice(0, nbest);
  }
  /** teacher-forced ln P(tgt | src) (as bhc.xlit_model.score_pairs) */
  scorePair(enc, tgt) {
    const ids = encTgt(tgt), cache = this.newCache(1), out = [new Float64Array(V)]; let tok = [BOS], s = 0;
    for (let t = 0; t < ids.length; t++) { this.step(enc, cache, [0], tok, t, out); s += out[0][ids[t]]; tok = [ids[t]]; }
    return s;
  }
}

// ------------------------------------------------------------------ lexicon + bigram LM
function readVarints(b, n, pos) {
  const out = new Uint32Array(n);
  for (let i = 0; i < n; i++) { let v = 0, sh = 0, c; do { c = b[pos++]; v += (c & 0x7f) * 2 ** sh; sh += 7; } while (c >= 0x80); out[i] = v; }
  return [out, pos];
}
const unpack4 = (b, n) => { const o = new Uint8Array(n); for (let i = 0; i < n; i++) o[i] = (i & 1) ? b[i >> 1] & 15 : b[i >> 1] >> 4; return o; };

export class LexLM {
  constructor(lexBuf, lmBuf) {
    if (!lexBuf) {                                                              // core-only: empty lexicon, no LM
      this.words = []; this.sortedWords = []; this.uni = new Float32Array(0); this.N = 0; this.unk = 0; this.alpha = true; this.hasLM = false; return;
    }
    const b = new Uint8Array(lexBuf), dv = new DataView(b.buffer, b.byteOffset, b.byteLength); const words = [];
    const decodeFC = (P, S, nWords) => { let prev = [], j = 0, pi = 0;
      while (words.length < nWords) { const k = P ? P[pi++] : S[j++]; const cur = prev.slice(0, k);
        for (;;) { const c = S[j++], ch = c & 0x7f; if (ch !== 0x7f) cur.push(ch); if (c & 0x80) break; }
        words.push(String.fromCharCode(...cur.map((x) => 0x900 + x))); prev = cur; } };
    if (b[0] === 0x4c && b[1] === 0x58 && b[2] === 0x34 && b[3] === 0) {      // "LX4\0"
      const N = dv.getUint32(4, true), nfc = dv.getUint32(8, true), NB = dv.getUint32(16, true); this.unk = dv.getFloat32(12, true);
      let pos = 20; const ucb = new Float32Array(NB); for (let i = 0; i < NB; i++) ucb[i] = dv.getFloat32(pos + 4 * i, true); pos += 4 * NB;
      const band = unpack4(b.subarray(pos, pos + ((N + 1) >> 1)), N); pos += (N + 1) >> 1;
      this.uni = new Float32Array(N); for (let i = 0; i < N; i++) this.uni[i] = ucb[band[i]];
      decodeFC(b.subarray(pos, pos + N), b.subarray(pos + N, pos + N + nfc), N); this.N = N; this.alpha = true;
    } else {                                                                     // v2 (frequency-bucketed)
      const N = dv.getUint32(0, true), nb = dv.getUint32(4, true), nfc = dv.getUint32(8, true); this.unk = dv.getFloat32(12, true);
      let [bn, pos] = readVarints(b, nb, 16); const blp = []; for (let i = 0; i < nb; i++) blp.push(f16(dv.getUint16(pos + 2 * i, true))); pos += 2 * nb;
      this.uni = new Float32Array(N); let w = 0; for (let i = 0; i < nb; i++) for (let k = 0; k < bn[i]; k++) this.uni[w++] = blp[i];
      decodeFC(null, b.subarray(pos, pos + nfc), N); this.N = N; this.alpha = false;
    }
    this.words = words;
    let sorted = this.alpha; for (let i = 1; sorted && i < words.length; i++) if (!(words[i - 1] < words[i])) sorted = false;
    if (!sorted) { this.map = new Map(); words.forEach((w, i) => this.map.set(w, i)); }
    this.sortedWords = sorted ? words : [...new Set(words)].sort();
    this.hasLM = false;
    if (lmBuf) this._loadLM(new Uint8Array(lmBuf));
  }
  id(w) {
    if (this.map) { const i = this.map.get(w); return i === undefined ? null : i; }
    let lo = 0, hi = this.words.length; while (lo < hi) { const m = (lo + hi) >> 1; if (this.words[m] < w) lo = m + 1; else hi = m; }
    return lo < this.words.length && this.words[lo] === w ? lo : null;
  }
  _loadLM(b) {
    const dv = new DataView(b.buffer, b.byteOffset, b.byteLength), N = this.N;
    const nbg = dv.getUint32(4, true), nh = dv.getUint32(16, true); let pos = 20;
    const cb = [], cbb = []; for (let i = 0; i < 16; i++) cb.push(dv.getFloat32(pos + 4 * i, true)); pos += 64;
    for (let i = 0; i < 16; i++) cbb.push(dv.getFloat32(pos + 4 * i, true)); pos += 64;
    let cnt, delta; [cnt, pos] = readVarints(b, N + 1, pos); [delta, pos] = readVarints(b, nbg, pos);
    const q = unpack4(b.subarray(pos, pos + ((nbg + 1) >> 1)), nbg); pos += (nbg + 1) >> 1;
    const qb = unpack4(b.subarray(pos, pos + ((nh + 1) >> 1)), nh);
    this.off = new Uint32Array(N + 2); this.succ = new Uint32Array(nbg); this.bq = q; this.cb = Float32Array.from(cb);
    this.bow = new Float32Array(N + 1); let i = 0, hi = 0;
    for (let h = 0; h <= N; h++) {
      this.off[h] = i; const n = cnt[h]; if (!n) continue;
      this.bow[h] = cbb[qb[hi++]]; let acc = -1;
      for (let k = 0; k < n; k++) { acc = acc < 0 ? delta[i] : acc + delta[i] + 1; this.succ[i++] = acc; }
    }
    this.off[N + 1] = i; this.hasLM = nbg > 0;
  }
  unigram(wid) { return wid === null ? this.unk : wid === this.N ? Math.log(0.04) : this.uni[wid]; }
  /** ln P(wid | prev); prev null = sentence start; wid null = OOV; wid N = </s> */
  logp(prev, wid) {
    const h = prev === null ? this.N : prev;
    if (wid !== null && this.hasLM) {
      let lo = this.off[h], hi = this.off[h + 1];
      while (lo < hi) { const m = (lo + hi) >> 1; if (this.succ[m] < wid) lo = m + 1; else hi = m; }
      if (lo < this.off[h + 1] && this.succ[lo] === wid) return this.cb[this.bq[lo]];
    }
    return (this.hasLM ? this.bow[h] : 0) + this.unigram(wid);
  }
}

/** lazy lexicon trie over the sorted word list (same node semantics as bhc/lextrie.py) */
class LazyTrie {
  constructor(sortedWords) { this.w = sortedWords; this.nodes = [[0, sortedWords.length, 0]]; this.ids = new Map([["0,0," + sortedWords.length, 0]]); this.cache = new Map(); this.allow = new Map(); }
  _bisect(x, lo, hi) { const w = this.w; while (lo < hi) { const m = (lo + hi) >> 1; if (w[m] < x) lo = m + 1; else hi = m; } return lo; }
  children(n) {
    let c = this.cache.get(n); if (c) return c;
    const [lo, hi, d] = this.nodes[n], w = this.w; c = new Map(); let pos = lo;
    if (pos < hi && w[pos].length === d) pos++;
    while (pos < hi) {
      const ch = w[pos].charCodeAt(d), pre = w[pos].slice(0, d);
      const end = this._bisect(pre + String.fromCharCode(ch + 1), pos, hi);
      const key = pos + "," + (d + 1) + "," + end; let nid = this.ids.get(key);
      if (nid === undefined) { nid = this.nodes.length; this.nodes.push([pos, end, d + 1]); this.ids.set(key, nid); }
      c.set(ch - 0x900 + 4, nid); pos = end;
    }
    if (this.cache.size > 400000) { this.cache.clear(); this.allow.clear(); }
    this.cache.set(n, c); return c;
  }
  final(n) { const [lo, , d] = this.nodes[n]; return lo < this.w.length && this.w[lo].length === d; }
  allowed(n) { let a = this.allow.get(n); if (!a) { a = [...this.children(n).keys()]; if (this.final(n)) a.push(EOS); this.allow.set(n, a); } return a; }
  child(n, v) { return this.children(n).get(v); }
}

// ------------------------------------------------------------------ language ID (char-CNN + BiGRU)
const LID_CH = {}; [..."abcdefghijklmnopqrstuvwxyz'"].forEach((c, i) => (LID_CH[c] = i + 3));
const WMAX = 16, MODES3 = ["english", "romanized_hindi", "hinglish"];
const RE_LATIN_APOS = /^[A-Za-z]+(?:'[A-Za-z]+)?$/, RE_DEVA = /^[\u0900-\u0963\u0971-\u097F]+$/;
function whash(w, n) { let h = 2166136261; for (const ch of new TextEncoder().encode(w.toLowerCase())) h = Math.imul(h ^ ch, 16777619) >>> 0; return h % n; }

export class LID {
  constructor(w) {
    this.cfg = w.cfg; this.x = w.extra || {}; const g = (k) => w.T[k] && w.T[k].data;
    Object.assign(this, { ce: g("ce.weight"), c1: g("c1.weight"), c1b: g("c1.bias"), c2: g("c2.weight"), c2b: g("c2.bias"), wemb: g("wemb.weight"),
      wih: g("gru.weight_ih_l0"), whh: g("gru.weight_hh_l0"), bih: g("gru.bias_ih_l0"), bhh: g("gru.bias_hh_l0"),
      wihR: g("gru.weight_ih_l0_reverse"), whhR: g("gru.weight_hh_l0_reverse"), bihR: g("gru.bias_ih_l0_reverse"), bhhR: g("gru.bias_hh_l0_reverse"),
      tw: g("tok.weight"), tb: g("tok.bias"), s0: g("sent.0.weight"), s0b: g("sent.0.bias"), s2: g("sent.2.weight"), s2b: g("sent.2.bias") });
    this.nParams = Object.values(w.T).reduce((a, t) => a + t.data.length, 0);
  }
  _wvec(word) {
    const { ce: E, cf } = this.cfg; const ids = new Array(WMAX).fill(0); const w = [...word.toLowerCase()].slice(0, WMAX - 2);
    ids[0] = 1; w.forEach((c, i) => (ids[i + 1] = LID_CH[c] ?? 2)); ids[w.length + 1] = 2;
    const x = new Float32Array(E * WMAX); for (let t = 0; t < WMAX; t++) for (let i = 0; i < E; i++) x[i * WMAX + t] = this.ce[ids[t] * E + i];
    const conv = (inp, cin, W, b) => { const o = new Float32Array(cf * WMAX);
      for (let oc = 0; oc < cf; oc++) for (let t = 0; t < WMAX; t++) { let s = b[oc];
        for (let ic = 0; ic < cin; ic++) for (let k = 0; k < 3; k++) { const tt = t + k - 1; if (tt >= 0 && tt < WMAX) s += W[(oc * cin + ic) * 3 + k] * inp[ic * WMAX + tt]; }
        o[oc * WMAX + t] = s > 0 ? s : 0; } return o; };
    const h1 = conv(x, E, this.c1, this.c1b), h2 = conv(h1, cf, this.c2, this.c2b);
    const wh = this.cfg.wh, wd = this.cfg.wd, v = new Float32Array(cf + (wh ? wd : 0));
    for (let oc = 0; oc < cf; oc++) { let m = -Infinity; for (let t = 0; t < WMAX; t++) { const val = ids[t] === 0 ? -1e4 : h2[oc * WMAX + t] + h1[oc * WMAX + t]; if (val > m) m = val; } v[oc] = m; }
    if (wh) { const r = whash(word, wh); for (let i = 0; i < wd; i++) v[cf + i] = this.wemb[r * wd + i]; }
    return v;
  }
  _gru(xs, Wih, Whh, bih, bhh, rev) {
    const H = this.cfg.hid, nin = xs[0].length, T = xs.length, out = new Array(T); let h = new Float32Array(H);
    const gi = new Float32Array(3 * H), gh = new Float32Array(3 * H);
    for (let s = 0; s < T; s++) {
      const t = rev ? T - 1 - s : s; linear(xs[t], 0, Wih, bih, gi, 0, nin, 3 * H); linear(h, 0, Whh, bhh, gh, 0, H, 3 * H);
      const nh = new Float32Array(H);
      for (let i = 0; i < H; i++) { const r = sigmoid(gi[i] + gh[i]), z = sigmoid(gi[H + i] + gh[H + i]), n = Math.tanh(gi[2 * H + i] + r * gh[2 * H + i]); nh[i] = (1 - z) * n + z * h[i]; }
      h = nh; out[t] = h;
    }
    return out;
  }
  /** Latin words -> {pen: P(EN) per word, ps: [english, romanized_hindi, hinglish]} */
  run(words) {
    if (!words.length) return { pen: [], ps: null };
    const H = this.cfg.hid, xs = words.map((w) => this._wvec(w)), T = xs.length, nin = xs[0].length;
    const f = this._gru(xs, this.wih, this.whh, this.bih, this.bhh, false), r = this._gru(xs, this.wihR, this.whhR, this.bihR, this.bhhR, true);
    const pen = [], hm = new Float32Array(2 * H), hx = new Float32Array(2 * H).fill(-1e4), z = new Float32Array(2 * H + nin), lo = new Float32Array(2);
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < H; i++) { z[i] = f[t][i]; z[H + i] = r[t][i]; } z.set(xs[t], 2 * H);
      linear(z, 0, this.tw, this.tb, lo, 0, 2 * H + nin, 2); const m = Math.max(lo[0], lo[1]), e0 = Math.exp(lo[0] - m), e1 = Math.exp(lo[1] - m); pen.push(e0 / (e0 + e1));
      for (let i = 0; i < 2 * H; i++) { hm[i] += z[i] / T; if (z[i] > hx[i]) hx[i] = z[i]; }
    }
    const sin = new Float32Array(4 * H + 1); sin.set(hm, 0); sin.set(hx, 2 * H); sin[4 * H] = pen.reduce((a, b) => a + b, 0) / T;
    const h1 = new Float32Array(32); linear(sin, 0, this.s0, this.s0b, h1, 0, 4 * H + 1, 32); for (let i = 0; i < 32; i++) h1[i] = Math.max(0, h1[i]);
    const s = new Float32Array(3); linear(h1, 0, this.s2, this.s2b, s, 0, 32, 3); const m = Math.max(...s); const e = [...s].map((v) => Math.exp(v - m)); const Z = e.reduce((a, b) => a + b, 0);
    return { pen, ps: e.map((v) => v / Z) };
  }
  tag(tokens) {
    const lat = tokens.filter((t) => RE_LATIN_APOS.test(t)); const { pen } = this.run(lat); let k = 0; const th = this.x.tok_th ?? 0.5;
    return tokens.map((t) => (RE_DEVA.test(t) ? "DEV" : RE_LATIN_APOS.test(t) ? (pen[k++] >= th ? "EN" : "HI") : "OTHER"));
  }
  mode(tokens) {
    const nd = tokens.filter((t) => RE_DEVA.test(t)).length, nl = tokens.filter((t) => RE_LATIN_APOS.test(t)).length;
    if (nd && !nl) return "devanagari";
    if (nd && nl) return nd / (nd + nl) >= (this.x.dev_frac ?? 0.5) ? "devanagari" : "mixed_script";
    if (!nl) return "english";
    const { ps } = this.run(tokens.filter((t) => RE_LATIN_APOS.test(t))); const bias = this.x.mode_bias || [0, 0, 0];
    let best = 0, bv = -Infinity; ps.forEach((p, i) => { const v = Math.log(p + 1e-9) + bias[i]; if (v > bv) { bv = v; best = i; } });
    return MODES3[best];
  }
}

// ------------------------------------------------------------------ tokenizer + policy tables
export const TOKEN_RE = /(https?:\/\/\S+|www\.\S+|[\p{L}\p{N}_.+-]+@[\p{L}\p{N}_-]+\.[\p{L}\p{N}_.]+|[@#][\p{L}\p{N}_]+|[A-Za-z]+(?:'[A-Za-z]+)?|[\u0900-\u0963\u0971-\u097F]+|[0-9\u0966-\u096F]+(?:[.,:][0-9\u0966-\u096F]+)*|[\u0964\u0965]|[^\sA-Za-z0-9\u0900-\u097F])/gu;
const RE_LATIN = /^[A-Za-z]+$/;
const RE_ACRO = /^[b-df-hj-np-tv-z]{2,7}$/;
const LETTER = Object.fromEntries([..."abcdefghijklmnopqrstuvwxyz"].map((c, i) => [c, ("\u090f \u092c\u0940 \u0938\u0940 \u0921\u0940 \u0908 \u090f\u092b \u091c\u0940 \u090f\u091a \u0906\u0908 \u091c\u0947 \u0915\u0947 \u090f\u0932 \u090f\u092e \u090f\u0928 " +
  "\u0913 \u092a\u0940 \u0915\u094d\u092f\u0942 \u0906\u0930 \u090f\u0938 \u091f\u0940 \u092f\u0942 \u0935\u0940 \u0921\u092c\u094d\u0932\u094d\u092f\u0942 \u090f\u0915\u094d\u0938 \u0935\u093e\u0908 \u091c\u0947\u0921").split(" ")[i]]));
// Hinglish policy letter names (bhc/hinglish baseline): f -> एफ़, z -> ज़ेड
const LETTERS_H = { ...LETTER, f: "\u090f\u092b\u093c", z: "\u091c\u093c\u0947\u0921" };
const VAR_SWAPS = [["\u0949", "\u094b"], ["\u094b", "\u0949"], ["\u093e", "\u0949"], ["\u0949", "\u093e"], ["\u0903", ""], ["\u092b\u093c", "\u092b"], ["\u092b", "\u092b\u093c"],
  ["\u091c\u093c", "\u091c"], ["\u091c", "\u091c\u093c"], ["\u0901", "\u0902"], ["\u0902", "\u0901"]];
export const FEATS = ["sc", "scn", "inlex", "uni", "free0", "infree", "incon", "aw", "visarga", "nukta", "chandra", "acro", "variant", "frank",
  "skel", "skmatch", "lev", "sc_rel", "scn_rel", "uni_rel", "lenr", "visr", "hfin", "acro_nv",
  "ck1", "ck2", "ckr", "abbr", "abbr_r", "novow"];   // v2 casual features (append-only; older params use the first mu.length)
const BRANDS = new Set(`whatsapp google meet paytm amazon flipkart youtube instagram facebook gmail excel uber ola swiggy zomato
netflix linkedin github python java jira slack zoom iphone android windows microsoft apple samsung twitter telegram
chrome firefox safari office365 outlook teams spotify hotstar jio airtel phonepe gpay`.split(/\s+/));
const KEEP_RE = /^(https?:\/\/|www\.|[@#])|@.+\.|_|\d.*[A-Za-z]|[A-Za-z].*\d|^[a-z]+[A-Z]/;
const isUpper = (t) => /[A-Z]/.test(t) && t === t.toUpperCase();
const DEFAULTS = { beam: 8, nbest: 8, cbeam: 8, variants: true, acro: true, w: null, mu: null, sd: null, w_lm: 0.8, oov_pen_s: 4.0, w_ch_s: 1.0, use_lm: true,
  skel: false, skel_k: 200, skel_m: 16, skel_wu: 0.03, visr: false, acro_v: false,
  casual: false, cas_top: 300000, cas_n1: 6, cas_n2: 4, abbr: false, squeeze: 0, k1gate: 99, k2gate: 99 };
const parseTSV = (txt) => { const m = new Map(); for (const l of txt.split("\n")) { const i = l.indexOf("\t"); if (i > 0) m.set(l.slice(0, i).trim(), l.slice(i + 1).trim()); } return m; };
const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

// Sizes are checked against the manifest, never against Content-Length (a CDN redirect or an auth error page has its
// own, unrelated length); a wrong-size body (e.g. an HTML/plain-text error page served with 200) is rejected.
const checkSize = (b, expect, url) => { if (expect && b.length !== expect) throw new Error(`fetch ${url}: got ${b.length} bytes, manifest says ${expect}`); return b; };
async function fetchBytes(base, name, fetchImpl, expect = 0) {
  const url = base.endsWith("/") ? base + name : base + "/" + name;
  const r = await fetchImpl(url); if (!r.ok) throw new Error(`fetch ${url}: ${r.status}`);
  if (name.endsWith(".gz") && typeof DecompressionStream !== "undefined") return new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  return checkSize(new Uint8Array(await r.arrayBuffer()), expect, url);
}

// ------------------------------------------------------------------ consonant-skeleton index (bhc/skel.py; tables generated from it)
const SK_DEV = {"\u0915": "K", "\u0916": "K", "\u0917": "G", "\u0918": "G", "\u091a": "C", "\u091b": "C", "\u091c": "J", "\u091d": "J", "\u091f": "T", "\u0920": "T", "\u0924": "T", "\u0925": "T", "\u0921": "D", "\u0922": "D", "\u0926": "D", "\u0927": "D", "\u0919": "N", "\u091e": "N", "\u0923": "N", "\u0928": "N", "\u0929": "N", "\u092e": "N", "\u0902": "N", "\u0901": "N", "\u092a": "P", "\u092b": "P", "\u092c": "B", "\u092d": "B", "\u0930": "R", "\u0931": "R", "\u090b": "R", "\u0943": "R", "\u0932": "L", "\u0933": "L", "\u0935": "V", "\u0936": "S", "\u0937": "S", "\u0938": "S", "\u0939": "H", "\u0903": "H"};
const SK_ROM1 = {"k": "K", "q": "K", "g": "G", "j": "J", "z": "J", "t": "T", "d": "D", "n": "N", "m": "N", "p": "P", "f": "P", "b": "B", "r": "R", "l": "L", "v": "V", "w": "V", "s": "S", "h": "H"};
const SK_ASP = "bcdgjkpstz";
const DR_C = {"\u0915": "k", "\u0916": "kh", "\u0917": "g", "\u0918": "gh", "\u0919": "n", "\u091a": "ch", "\u091b": "chh", "\u091c": "j", "\u091d": "jh", "\u091e": "n", "\u091f": "t", "\u0920": "th", "\u0921": "d", "\u0922": "dh", "\u0923": "n", "\u0924": "t", "\u0925": "th", "\u0926": "d", "\u0927": "dh", "\u0928": "n", "\u092a": "p", "\u092b": "ph", "\u092c": "b", "\u092d": "bh", "\u092e": "m", "\u092f": "y", "\u0930": "r", "\u0932": "l", "\u0935": "v", "\u0936": "sh", "\u0937": "sh", "\u0938": "s", "\u0939": "h", "\u0933": "l"};
const DR_V = {"\u0905": "a", "\u0906": "aa", "\u0907": "i", "\u0908": "ee", "\u0909": "u", "\u090a": "oo", "\u090b": "ri", "\u090f": "e", "\u0910": "ai", "\u0913": "o", "\u0914": "au", "\u0911": "o"};
const DR_M = {"\u093e": "a", "\u093f": "i", "\u0940": "ee", "\u0941": "u", "\u0942": "oo", "\u0943": "ri", "\u0947": "e", "\u0948": "ai", "\u094b": "o", "\u094c": "au", "\u0949": "o", "\u0945": "e"};
const NUKTA_ROM = { k: "q", kh: "kh", g: "g", j: "z", ph: "f", d: "r", dh: "rh" };
export function devSkel(w) { let o = ""; for (const ch of w) { const c = SK_DEV[ch]; if (c && o[o.length - 1] !== c) o += c; } return o; }
export function romSkels(w, maxk = 4) {
  w = w.toLowerCase(); let outs = [""]; let i = 0; const n = w.length;
  while (i < n) {
    const ch = w[i]; let step = 1, opts;
    if ((ch === "t" || ch === "s") && w.startsWith("ion", i + 1)) { opts = ch === "t" ? ["SN", "TN"] : ["SN"]; step = 4; }
    else if (ch === "c") {
      const nx = i + 1 < n ? w[i + 1] : "";
      if (nx === "h") { opts = ["C", "K"]; step = 2; while (i + step < n && (w[i + step] === "c" || w[i + step] === "h")) step++; }
      else if (nx === "e" || nx === "i" || nx === "y") opts = ["S", "K"];
      else if (nx === "k") { opts = ["K"]; step = 2; }
      else opts = ["K", "S"];
    } else if (ch === "x") opts = ["KS"];
    else if (SK_ASP.includes(ch) && i + 1 < n && w[i + 1] === "h") { opts = [SK_ROM1[ch] || ""]; step = 2; while (i + step < n && w[i + step] === "h") step++; }
    else opts = [SK_ROM1[ch] || ""];
    const nw = [];
    for (const o of outs) for (const q of opts) { let s = o; for (const c of q) if (!s || s[s.length - 1] !== c) s += c; nw.push(s); }
    outs = [...new Set(nw)].slice(0, maxk); i += step;
  }
  return outs;
}
export function devRom(w) {
  const out = [], a = [...w], L = a.length;
  for (let j = 0; j < L; j++) {
    const ch = a[j];
    if (DR_C[ch] !== undefined) {
      out.push(DR_C[ch]); let nx = j + 1 < L ? a[j + 1] : "";
      if (nx === "\u093c") nx = j + 2 < L ? a[j + 2] : "";
      if (nx && DR_M[nx] === undefined && nx !== "\u094d" && j + 1 < L - 1) out.push("a");
    } else if (DR_V[ch] !== undefined) out.push(DR_V[ch]);
    else if (DR_M[ch] !== undefined) out.push(DR_M[ch]);
    else if (ch === "\u0902" || ch === "\u0901") out.push("n");
    else if (ch === "\u0903") out.push("h");
    else if (ch === "\u093c" && out.length) { const l = out[out.length - 1]; out[out.length - 1] = NUKTA_ROM[l] ?? l; }
  }
  return out.join("");
}
export function lev(a, b) {
  if (a.length < b.length) [a, b] = [b, a];
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) cur.push(Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] !== b[j - 1] ? 1 : 0)));
    prev = cur;
  }
  return prev[b.length];
}
class SkelIndex {
  constructor(lm) {
    const b = new Map(), N = lm.words.length;
    for (let i = 0; i < N; i++) { const k = devSkel(lm.words[i]); if (k) { let v = b.get(k); if (!v) b.set(k, (v = [])); v.push(i); } }
    for (const v of b.values()) v.sort((x, y) => (lm.uni[y] - lm.uni[x]) || (x - y));
    this.b = b;
  }
  lookup(roman, topk = 24) {
    const seen = [], S = new Set();
    for (const k of romSkels(roman)) { const v = this.b.get(k); if (!v) continue; for (const i of v.slice(0, topk)) if (!S.has(i)) { S.add(i); seen.push(i); } }
    return seen;
  }
}
// ------------------------------------------------------------------ casual / chat-romanization keys (bhc/casual.py; keep 1:1)
const CAS_DC = {"\u0915": "k", "\u0916": "k", "\u0917": "g", "\u0918": "g", "\u091a": "c", "\u091b": "c", "\u091c": "j", "\u091d": "j", "\u091f": "t", "\u0920": "t", "\u0924": "t", "\u0925": "t", "\u0921": "d", "\u0922": "d", "\u0926": "d", "\u0927": "d", "\u0923": "n", "\u0928": "n", "\u0929": "n", "\u092a": "p", "\u092b": "p", "\u092c": "b", "\u092d": "b", "\u092e": "m", "\u092f": "y", "\u0930": "r", "\u0931": "r", "\u0932": "l", "\u0933": "l", "\u0935": "v", "\u0936": "s", "\u0937": "s", "\u0938": "s", "\u0939": "h", "\u0958": "k", "\u0959": "k", "\u095a": "g", "\u095b": "j", "\u095c": "R", "\u095d": "R", "\u095e": "p", "\u095f": "y"};
const CAS_DV = {"\u0905": "a", "\u0906": "a", "\u093e": "a", "\u0907": "i", "\u0908": "i", "\u093f": "i", "\u0940": "i", "\u0909": "u", "\u090a": "u", "\u0941": "u", "\u0942": "u", "\u090f": "e", "\u0910": "e", "\u0947": "e", "\u0948": "e", "\u0945": "e", "\u090d": "e", "\u0913": "o", "\u0914": "o", "\u0911": "o", "\u094b": "o", "\u094c": "o", "\u0949": "o", "\u090b": "r", "\u0943": "r"};
export const ABBR = {"h": ["\u0939\u0948", "\u0939\u0948\u0902"], "hy": ["\u0939\u0948"], "hn": ["\u0939\u093e\u0901", "\u0939\u0948\u0902"], "hm": ["\u0939\u092e", "\u0939\u092e\u094d\u092e"], "k": ["\u0915\u0947", "\u0915\u0940", "\u0913\u0915\u0947"], "ki": ["\u0915\u0940", "\u0915\u093f"], "n": ["\u0928\u093e", "\u0928"], "ni": ["\u0928\u0939\u0940\u0902", "\u0928\u0940"], "nai": ["\u0928\u0939\u0940\u0902", "\u0928\u0908"], "nhi": ["\u0928\u0939\u0940\u0902"], "nhe": ["\u0928\u0939\u0940\u0902"], "nahi": ["\u0928\u0939\u0940\u0902"], "kr": ["\u0915\u0930"], "krna": ["\u0915\u0930\u0928\u093e"], "kro": ["\u0915\u0930\u094b"], "tm": ["\u0924\u0941\u092e"], "tu": ["\u0924\u0942"], "mai": ["\u092e\u0948\u0902", "\u092e\u0947\u0902"], "me": ["\u092e\u0947\u0902", "\u092e\u0948\u0902"], "m": ["\u092e\u0948\u0902", "\u092e\u0947\u0902"], "thk": ["\u0920\u0940\u0915"], "tk": ["\u0920\u0940\u0915", "\u0924\u0915"], "yr": ["\u092f\u093e\u0930"], "yrr": ["\u092f\u093e\u0930"], "plz": ["\u092a\u094d\u0932\u0940\u091c\u093c"], "pls": ["\u092a\u094d\u0932\u0940\u091c\u093c"], "plzz": ["\u092a\u094d\u0932\u0940\u091c\u093c"], "tq": ["\u0925\u0948\u0902\u0915 \u092f\u0942"], "ty": ["\u0925\u0948\u0902\u0915 \u092f\u0942"], "thx": ["\u0925\u0948\u0902\u0915\u094d\u0938"], "thnx": ["\u0925\u0948\u0902\u0915\u094d\u0938"], "thnks": ["\u0925\u0948\u0902\u0915\u094d\u0938"], "gn": ["\u0917\u0941\u0921 \u0928\u093e\u0907\u091f"], "gm": ["\u0917\u0941\u0921 \u092e\u0949\u0930\u094d\u0928\u093f\u0902\u0917"], "ok": ["\u0913\u0915\u0947"], "okk": ["\u0913\u0915\u0947"], "kk": ["\u0913\u0915\u0947"], "sry": ["\u0938\u0949\u0930\u0940"], "bro": ["\u092c\u094d\u0930\u094b"], "msg": ["\u092e\u0948\u0938\u0947\u091c"], "bday": ["\u092c\u0930\u094d\u0925\u0921\u0947"], "clg": ["\u0915\u0949\u0932\u0947\u091c"], "ofc": ["\u0911\u092b\u093c\u093f\u0938"], "pic": ["\u092a\u093f\u0915"], "bhai": ["\u092d\u093e\u0908"], "bht": ["\u092c\u0939\u0941\u0924"], "bhot": ["\u092c\u0939\u0941\u0924"], "bohot": ["\u092c\u0939\u0941\u0924"], "pta": ["\u092a\u0924\u093e"], "kb": ["\u0915\u092c"], "jb": ["\u091c\u092c"], "sb": ["\u0938\u092c"], "mtlb": ["\u092e\u0924\u0932\u092c"], "kch": ["\u0915\u0941\u091b"], "kuch": ["\u0915\u0941\u091b"]};
const CAS_VOW = new Set(["a", "e", "i", "o", "u"]), CAS_ASP = new Set([..."kgjtdpbc"]);
function casFin(s) { let o = ""; for (let i = 0; i < s.length; i++) { const ch = s[i]; if (ch === "a" && i > 0) continue; if (o && o[o.length - 1] === ch) continue; o += ch; } return o; }
export function k2Of(k1) {
  if (!k1) return "";
  let s = k1[0]; for (const c of k1.slice(1)) if (!CAS_VOW.has(c)) s += c;
  if (s && CAS_VOW.has(s[0])) s = s.slice(1) || s;
  let o = ""; for (const ch of s) if (!(o && o[o.length - 1] === ch)) o += ch; return o;
}
export function devKeys(w) {
  const a = [...w], raw = [];
  for (let i = 0; i < a.length; i++) {
    const ch = a[i];
    if (ch === "\u093c") { if (raw.length && raw[raw.length - 1] === "d" && i > 0 && (a[i - 1] === "\u0921" || a[i - 1] === "\u0922")) raw[raw.length - 1] = "R"; continue; }
    if (CAS_DC[ch] !== undefined) raw.push(CAS_DC[ch]); else if (CAS_DV[ch] !== undefined) raw.push(CAS_DV[ch]);
  }
  const s = raw.join(""); if (!s) return [];
  const ks = [...new Set([casFin(s.split("R").join("d")), casFin(s.split("R").join("r"))])].filter((k) => k);
  return ks.sort();
}
export function romKeys(t, cap = 12) {
  t = t.toLowerCase().replace(/[^a-z]/g, ""); if (!t) return [[], []];
  t = t.replace(/(.)\1{2,}/g, "$1");
  t = t.split("chh").join("c").split("cch").join("c").split("ch").join("c").split("sh").join("s");
  t = t.split("x").join("ks").split("q").join("k").split("z").join("j").split("f").join("p").split("w").join("v");
  const alts = [], L = t.length, V = (c) => CAS_VOW.has(c); let i = 0;
  while (i < L) {
    const c = t[i], nx = i + 1 < L ? t[i + 1] : "", prev = i > 0 ? t[i - 1] : "";
    if (c === "h" && CAS_ASP.has(prev) && i > 0) { alts.push(["", "h"]); i += 1; continue; }
    if (nx && (c === "a" || c === "e") && (nx === "i" || nx === "y") && (i + 2 >= L || !V(t[i + 2]))) {
      if (c === "a" && nx === "i") { alts.push(["e", "ai"]); i += 2; continue; }
      if (c === "a" && nx === "y" && i + 2 >= L) { alts.push(["e"]); i += 2; continue; }
      if (c === "e" && nx === "y" && i + 2 >= L) { alts.push(["e"]); i += 2; continue; }
    }
    if (nx && (c === "a" || c === "o") && "uvw".includes(nx) && (i + 2 >= L || !V(t[i + 2])) && c + nx !== "av") { alts.push(["o", c + "u"]); i += 2; continue; }
    if (c === "o" && nx === "u") { alts.push(["o", "u"]); i += 2; continue; }
    if (c === "e" && nx === "e") { alts.push(["i"]); i += 2; continue; }
    if (c === "o" && nx === "o") { alts.push(["u", "o"]); i += 2; continue; }
    if (c === "e" && nx === "i" && (i + 2 >= L || !V(t[i + 2]))) { alts.push(["e"]); i += 2; continue; }
    if (c === "e" && nx === "h" && i + 2 < L && !V(t[i + 2]) && i > 0) { alts.push(["e", ""]); i += 1; continue; }
    if (nx && c === "i" && "aeou".includes(nx) && i > 0) { alts.push(["y", "i"]); i += 1; continue; }
    if (c === "y" && i === L - 1 && prev && !V(prev)) { alts.push(["e", "i"]); i += 1; continue; }
    if (c === "n" && V(prev) && i > 0 && (i === L - 1 || (nx && !V(nx) && nx !== "y"))) { alts.push(["n", ""]); i += 1; continue; }
    if ((c === "i" || c === "u") && prev === "r" && i >= 2 && !V(t[i - 2])) { alts.push([c, ""]); i += 1; continue; }
    alts.push([c]); i += 1;
  }
  let outs = [""];
  for (const a of alts) { const nxt = []; for (const o of outs) for (const x of a) nxt.push(o + x); outs = [...new Set(nxt)].slice(0, 64); }
  const k1 = [], seen = new Set();
  for (const o of outs) { const k = casFin(o); if (k && !seen.has(k)) { seen.add(k); k1.push(k); } }
  const k1c = k1.slice(0, cap); const k2 = [...new Set(k1c.map(k2Of).filter((k) => k))];
  return [k1c, k2];
}
export function squeezeIn(t, mode = 0) {
  if (!mode) return t;
  if (mode === 1) return t.replace(/([a-z])\1{2,}/g, "$1");
  return t.replace(/([a-z])\1{2,}/g, (m, c) => (/[aeo]/.test(c) ? c + c : c));
}
class CasualIndex {
  constructor(lm, topN = 300000, perKey = 8) {
    const N = lm.words.length, uni = lm.uni, order = Array.from({ length: N }, (_, i) => i);
    order.sort((x, y) => (uni[y] - uni[x]) || (x - y));
    this.k1 = new Map(); this.k2 = new Map();
    const put = (m, k, i) => { let b = m.get(k); if (!b) m.set(k, (b = [])); if (b.length < perKey && !b.includes(i)) b.push(i); };
    for (let r = 0; r < Math.min(N, topN); r++) { const i = order[r]; for (const k of devKeys(lm.words[i])) { put(this.k1, k, i); const k2 = k2Of(k); if (k2) put(this.k2, k2, i); } }
  }
  lookup(roman, n1 = 6, n2 = 4) {
    const [k1, k2] = romKeys(roman), r1 = [], r2 = [];
    for (const k of k1) for (const i of this.k1.get(k) || []) if (!r1.includes(i)) r1.push(i);
    for (const k of k2) for (const i of this.k2.get(k) || []) if (!r2.includes(i)) r2.push(i);
    return [r1.slice(0, n1 * 2), r2.slice(0, n2 * 2)];
  }
}
const VIS_RE = /[aeiou]h$/;

// ------------------------------------------------------------------ the engine
export class BhashaCore {
  /**
   * Load a bundle (directory with manifest.json) from a URL (browser / worker) or via a custom fetch (Node: file loader).
   * dict: true (default) = also load the dictionary pack and wait for it; false = core only (call loadDict() later).
   * cache: Cache API cache name for the dictionary pack (browser / worker; default "aksharalp-dict"), or false.
   */
  static async load(base, { fetch: fetchImpl = globalThis.fetch, onProgress, dict = true, cache = "aksharalp-dict" } = {}) {
    const t0 = now(); const txt = (b) => new TextDecoder().decode(b);
    let man; try { man = JSON.parse(txt(await fetchBytes(base, "manifest.json", fetchImpl))); } catch { man = { files: { model: "xlit.q4", lex: "lex.bin", lm: "lm.bin", params: "params.json", lid: "lid.int8", loan: "loan.tsv", natural: "natural_hi.tsv" } }; }
    const F = man.files, SZ = man.sizes || {}, get = async (n, opt) => { if (!n) return null; try { const b = await fetchBytes(base, n, fetchImpl, SZ[n] && SZ[n].bytes); onProgress && onProgress(n); return b; } catch (e) { if (opt) return null; throw e; } };
    const [mb, lexb, lmb, pb, lidb, loanb, natb] = await Promise.all([get(F.model), get(F.lex, true), get(F.lm, true), get(F.params, true), get(F.lid, true), get(F.loan, true), get(F.natural, true)]);
    const e = new BhashaCore({ model: mb, lex: lexb, lm: lmb, params: pb ? JSON.parse(txt(pb)) : {}, lid: lidb, loan: loanb ? txt(loanb) : null, natural: natb ? txt(natb) : null, manifest: man });
    e.base = base; e.fetchImpl = fetchImpl;
    if (dict && man.packs && man.packs.dict) await e.loadDict({ onProgress, cache });
    e.loadMs = now() - t0; return e;
  }
  /** Fetch (or read from cache) the dictionary pack and attach it. Returns true on success; on any failure the engine
   *  keeps working in core-only mode and the error is kept in this.dictError. */
  async loadDict({ onProgress, cache = "aksharalp-dict" } = {}) {
    const pk = this.manifest && this.manifest.packs && this.manifest.packs.dict; if (!pk) return false;
    const dir = pk.dir.endsWith("/") ? pk.dir : pk.dir + "/", fetchImpl = this.fetchImpl || globalThis.fetch;
    const useCache = cache && typeof caches !== "undefined";
    const get = async (n) => {
      if (!n) return null;
      const ver = (pk.sizes && pk.sizes[n] && pk.sizes[n].sha256) || "", expect = (pk.sizes && pk.sizes[n] && pk.sizes[n].bytes) || 0;
      if (useCache) {
        try {
          const url = new URL(dir + n, new URL(this.base.endsWith("/") ? this.base : this.base + "/", globalThis.location && globalThis.location.href)).href;
          const c = await caches.open(cache), key = url + "?v=" + ver.slice(0, 16), hit = await c.match(key);
          if (hit) { const hb = new Uint8Array(await hit.arrayBuffer()); if (!expect || hb.length === expect) { onProgress && onProgress(n, "cache"); return hb; } await c.delete(key); }
          const r = await fetchImpl(url); if (!r.ok) throw new Error(`fetch ${url}: ${r.status}`);
          const b = checkSize(new Uint8Array(await r.arrayBuffer()), expect, url); try { await c.put(key, new Response(b)); } catch (_) {}   // stored as a fresh, non-redirected response
          onProgress && onProgress(n, "network"); return b;
        } catch (e) { if (String(e).includes("fetch ")) throw e; }
      }
      const b = await fetchBytes(this.base, dir + n, fetchImpl, expect); onProgress && onProgress(n, "network"); return b;
    };
    try {
      const [lexb, lmb, pb] = await Promise.all([get(pk.files.lex), get(pk.files.lm), get(pk.files.params)]);
      this.attachDict({ lex: lexb, lm: lmb, params: pb ? JSON.parse(new TextDecoder().decode(pb)) : {} });
      this.dictInfo = { name: pk.name || "dict", words: this.lm.N, bytes: pk.bytes, gz: pk.gz }; return true;
    } catch (e) { this.dictError = String(e && e.message || e); return false; }
  }
  /** attach an already-fetched dictionary pack: {lex, lm, params} (params override the core params) */
  attachDict({ lex, lm = null, params = {} }) {
    this.p = { ...DEFAULTS, ...this.coreParams, ...params };
    this._setLex(lex, lm); this.cache = new Map(); this.hasDict = this.lm.N > 0;
  }
  _setLex(lex, lm) {
    this.lm = new LexLM(lex, lm && this.p.use_lm ? lm : null);
    if (!this.lm.N) { this.p.cbeam = 0; this.p.skel = false; }
    this.cix = this.p.casual && this.lm.N ? new CasualIndex(this.lm, this.p.cas_top) : null;
    // the trie never contains the empty string (as in Python's LazyTrie), otherwise "" would take a constrained-beam slot
    const sw = this.lm.sortedWords, tw = sw.length && sw[0] === "" ? sw.slice(1) : sw;
    this.trie = this.p.cbeam ? new LazyTrie(tw) : null;
    this.skix = this.p.skel ? new SkelIndex(this.lm) : null;
  }
  constructor({ model, lex = null, lm = null, params = {}, lid = null, loan = null, natural = null, manifest = null }) {
    this.coreParams = params; this.p = { ...DEFAULTS, ...params }; this.manifest = manifest;
    this.model = new XlitModel(parseWeights(model));
    this._setLex(lex, lm); this.hasDict = this.lm.N > 0; this.dictInfo = null; this.dictError = null;
    this.lid = lid ? new LID(parseWeights(lid)) : null;
    this.loan = loan ? parseTSV(loan) : new Map();
    this.natural = natural ? parseTSV(natural) : new Map();
    this.cache = new Map();
  }
  info() {
    const s = this.manifest && this.manifest.sizes ? this.manifest.sizes : {};
    const used = Object.values(this.manifest ? this.manifest.files : {}).filter((f) => f && s[f]);
    return { params: this.model.nParams + (this.lid ? this.lid.nParams : 0), xlitParams: this.model.nParams, lidParams: this.lid ? this.lid.nParams : 0,
      lexWords: this.lm.N, bytes: used.reduce((a, f) => a + s[f].bytes, 0), gz: used.reduce((a, f) => a + s[f].gz, 0), hasLID: !!this.lid, hasLM: this.lm.hasLM,
      hasDict: this.hasDict, dict: this.dictInfo, dictError: this.dictError, hasLoan: this.loan.size > 0, hasNatural: this.natural.size > 0 };
  }

  /** candidate rows with reranker features for one (lower-cased) Latin word: [[devanagari, fv, wid], ...] */
  candFeats(word) {
    const p = this.p, w = squeezeIn(word.toLowerCase(), p.squeeze); const hit = this.cache.get(w); if (hit) return hit;
    const m = this.model, ids = encSrc(w), enc = m.encode(ids), S = ids.length;
    const free = m.beam(enc, S, { beam: p.beam, nbest: p.nbest });
    const con = p.cbeam && this.trie ? m.beam(enc, S, { beam: p.beam, nbest: p.nbest, trie: this.trie }) : [];
    const d = new Map();
    free.forEach(([s, sc], i) => { if (s) d.set(s, { sc, infree: 1, frank: i, free0: +(i === 0), beamEntry: 1 }); });
    for (const [s, sc] of con) if (s) { if (!d.has(s)) d.set(s, { sc, infree: 0, frank: p.nbest, free0: 0, beamEntry: 1 }); d.get(s).incon = 1; }
    if (p.variants) {
      const top = [...d.keys()].sort((a, b) => d.get(b).sc - d.get(a).sc).slice(0, 4);
      for (const s of top) for (const [a, b] of VAR_SWAPS) if (s.includes(a)) {
        const v = s.split(a).join(b); if (!d.has(v) && this.lm.id(v) !== null) d.set(v, { sc: m.scorePair(enc, v), infree: 0, frank: p.nbest, free0: 0, variant: 1 });
      }
    }
    if (p.acro && (RE_ACRO.test(w) || (p.acro_v && w.length >= 2 && w.length <= 4))) {
      const v = [...w].map((c) => LETTER[c]).join("");
      if (!d.has(v)) d.set(v, { sc: m.scorePair(enc, v), infree: 0, frank: p.nbest, free0: 0, acro: 1 }); else d.get(v).acro = 1;
    }
    if (p.visr && VIS_RE.test(w)) {                    // Aksharantar convention: literal word-final h -> visarga
      const top = [...d.keys()].filter((x) => d.get(x).beamEntry).sort((x, y) => d.get(y).sc - d.get(x).sc).slice(0, 2);
      for (const s of top) {
        const v = s.endsWith("\u0939") ? s.slice(0, -1) + "\u0903" : (!s.endsWith("\u0903") ? s + "\u0903" : null);
        if (v && !d.has(v)) d.set(v, { sc: m.scorePair(enc, v), infree: 0, frank: p.nbest, free0: 0, visr: 1 });
      }
    }
    if (this.skix) {
      const L = w.length + 1, words = this.lm.words, uni = this.lm.uni;
      const ids = this.skix.lookup(w, p.skel_k).map((i) => [i, lev(w, devRom(words[i])) / L - p.skel_wu * uni[i]])
        .sort((x, y) => x[1] - y[1]).slice(0, p.skel_m);
      for (const [i] of ids) { const v = words[i]; if (!d.has(v)) d.set(v, { sc: m.scorePair(enc, v), infree: 0, frank: p.nbest, free0: 0, skel: 1 }); else d.get(v).skel = 1; }
    }
    if (this.cix) {
      const [r1, r2] = this.cix.lookup(w, p.cas_n1, p.cas_n2), words = this.lm.words, nv = (w.match(/[aeiou]/g) || []).length;
      const ab = new Set(p.abbr && Object.prototype.hasOwnProperty.call(ABBR, w) ? ABBR[w] : []), s1 = new Set(r1.slice(0, p.cas_n1).map((i) => words[i]));
      for (const [key, ids, n] of [["ck1", r1, p.cas_n1], ["ck2", r2, p.cas_n2]]) ids.slice(0, n).forEach((i, rk) => {
        const v = words[i];
        if (!d.has(v)) {
          if (!ab.has(v) && ((s1.has(v) && nv > p.k1gate) || (!s1.has(v) && nv > p.k2gate))) return;   // vowel gate
          d.set(v, { sc: m.scorePair(enc, v), infree: 0, frank: p.nbest, free0: 0 });
        }
        const e = d.get(v); e[key] = 1; e.ckr = Math.min(e.ckr ?? 1, rk / n);
      });
    }
    if (p.abbr && Object.prototype.hasOwnProperty.call(ABBR, w)) ABBR[w].forEach((v, rk) => {
      if (!d.has(v)) d.set(v, { sc: m.scorePair(enc, v), infree: 0, frank: p.nbest, free0: 0 });
      const e = d.get(v); e.abbr = 1; e.abbr_r = rk;
    });
    const rows = [], sks = new Set(romSkels(w)), Lw = w.length + 1, vis = VIS_RE.test(w), novow = !/[aeiou]/.test(w);
    for (const [s, e] of d) {
      const wid = this.lm.id(s), L = [...s].length;
      rows.push([s, [e.sc, e.sc / (L + 1), +(wid !== null), wid !== null ? this.lm.unigram(wid) : 0, e.free0 || 0, e.infree || 0, e.incon || 0,
        +(s.includes("\u0949") || s.includes("\u0911")), +s.includes("\u0903"), +s.includes("\u093c"), +s.includes("\u0901"), e.acro || 0, e.variant || 0, (e.frank ?? p.nbest) / p.nbest,
        e.skel || 0, +sks.has(devSkel(s)), lev(w, devRom(s)) / Lw, 0, 0, 0, L / Lw, e.visr || 0, +(vis && s.endsWith("\u0903")), +(!!e.acro && novow),
        e.ck1 || 0, e.ck2 || 0, e.ckr ?? 1, e.abbr || 0, e.abbr_r ?? 3, +!/[aeiouy]/.test(w)], wid]);
    }
    if (rows.length) {
      let msc = -Infinity, mscn = -Infinity, mu = null;
      for (const [, fv] of rows) { msc = Math.max(msc, fv[0]); mscn = Math.max(mscn, fv[1]); if (fv[2]) mu = mu === null ? fv[3] : Math.max(mu, fv[3]); }
      for (const [, fv] of rows) { fv[17] = fv[0] - msc; fv[18] = fv[1] - mscn; fv[19] = fv[2] ? fv[3] - (mu ?? 0) : 0; }
    }
    if (this.cache.size > 20000) this.cache.clear();
    this.cache.set(w, rows); return rows;
  }
  score(fv) {
    const p = this.p; if (!p.w && !p.w1) return fv[0] + 0.2 * (fv[2] ? fv[3] : -25.0);
    const n = p.mu.length, z = new Array(n); for (let i = 0; i < n; i++) z[i] = (fv[i] - p.mu[i]) / p.sd[i];
    if (p.w1) {                                      // 1-hidden-layer tanh MLP reranker (fit on VALID only)
      let s = p.b2 || 0;
      for (let h = 0; h < p.w1.length; h++) { const r = p.w1[h]; let a = p.b1[h]; for (let i = 0; i < n; i++) a += r[i] * z[i]; s += p.w2[h] * Math.tanh(a); }
      return s;
    }
    let s = 0; for (let i = 0; i < Math.min(n, p.w.length); i++) s += p.w[i] * z[i]; return s;
  }
  /** word mode: top-k Devanagari candidates for a romanized word */
  word(w, k = 8) {
    if (!RE_LATIN.test(w)) return [{ text: w, score: 0 }];
    const rows = this.candFeats(w).map(([s, fv]) => ({ text: s, score: this.score(fv) }));
    return rows.sort((a, b) => b.score - a.score).slice(0, k);
  }
  /** sentence Viterbi over candidate lattices with the bigram LM (bhc/translit2.py decode_slots) */
  decodeSlots(slots, context = true) {
    const p = this.p, lm = this.lm, lat = [];
    for (const [kind, t] of slots) {
      if (kind === "x") {
        let sc = this.candFeats(t).map(([s, fv, wid]) => [s, this.score(fv), wid]);
        if (sc.length) {
          const mx = Math.max(...sc.map((x) => x[1])), lse = mx + Math.log(sc.reduce((a, x) => a + Math.exp(x[1] - mx), 0));
          sc = sc.map(([s, v, wid]) => [s, p.w_ch_s * (v - lse), wid]).sort((a, b) => b[1] - a[1]).slice(0, 12);
        }
        lat.push(sc.length ? sc : [[t, 0, null]]);
      } else {
        const wid = RE_DEVA.test(t) ? lm.id(t) ?? -1 : -2; lat.push([[t, 0, wid]]);
      }
    }
    const post = lat.map((o) => o.map(([s, v]) => [s, v]));      // per-slot candidate list (for UI chips)
    if (!context || !p.use_lm || !lm.hasLM) return { out: lat.map((o) => o.reduce((a, b) => (b[1] > a[1] ? b : a))[0]), lat: post };
    let beams = [[0, null, []]];
    for (const opts of lat) {
      if (opts[0][2] === -2 && opts.length === 1) { beams = beams.map(([s, h, ch]) => [s, h, ch.concat([opts[0][0]])]); continue; }
      const best = new Map();
      for (const [s, h, ch] of beams) for (const [cand, csc, wid] of opts) {
        const w = wid === null || wid === -1 ? null : wid;
        const tot = s + csc + p.w_lm * (lm.logp(h, w) - (w === null ? p.oov_pen_s : 0));
        if (!best.has(cand) || tot > best.get(cand)[0]) best.set(cand, [tot, w, ch.concat([cand])]);
      }
      beams = [...best.values()].sort((a, b) => b[0] - a[0]).slice(0, 16);
    }
    let bb = null, bv = -Infinity;
    for (const b of beams) { const v = b[0] + p.w_lm * lm.logp(b[1], lm.N); if (v > bv) { bv = v; bb = b; } }
    return { out: bb[2], lat: post };
  }
  /** plain Track-B sentence conversion (bhc/translit2.py convert) */
  convertPlain(text) {
    const spans = [...text.matchAll(TOKEN_RE)].map((m) => [m.index, m.index + m[0].length, m[0]]);
    const { out } = this.decodeSlots(spans.map(([, , t]) => (RE_LATIN.test(t) ? ["x", t] : ["fix", t])));
    if (out.length && out[out.length - 1] === ".") out[out.length - 1] = "\u0964";
    let s = "", pos = 0; spans.forEach(([a, b], i) => { s += text.slice(pos, a) + out[i]; pos = b; }); return s + text.slice(pos);
  }

  /**
   * Full pipeline: tokenise -> language ID -> policy (keep / acronym / loanword / glossary) -> contextual decoding.
   * @param {string} text
   * @param {{mode?: 'conversational'|'natural'|'strict', k?: number, context?: boolean, overrides?: Object<number,string>}} opt
   *        context: false = word-by-word (no sentence LM)
   *        overrides: {tokenStartOffset: chosenDevanagari} pins a user-picked suggestion (re-decodes the rest in context)
   * @returns {{output: string, tokens: Array<{text,start,end,output,lang,source,candidates:Array<{text,score}>}>, sentence: string|null, ms: number}}
   */
  transliterate(text, { mode = "conversational", k = 5, overrides = {}, context = true } = {}) {
    const t0 = now(); const policy = mode === "strict" ? "strict" : "conversational";
    const spans = [...text.matchAll(TOKEN_RE)].map((m) => [m.index, m.index + m[0].length, m[0]]);
    const toks = spans.map((s) => s[2]);
    const tags = this.lid ? this.lid.tag(toks) : toks.map((t) => (RE_DEVA.test(t) ? "DEV" : RE_LATIN_APOS.test(t) ? (this.loan.has(t.toLowerCase()) ? "EN" : "HI") : "OTHER"));
    const slots = [], src = []; let prevBrand = false;
    for (let i = 0; i < toks.length; i++) {
      const t = toks[i], tag = tags[i], nxt = toks[i + 1] || "", low = t.toLowerCase(), ov = overrides[spans[i][0]];
      if (ov !== undefined) { slots.push(["fix", ov]); src.push("user"); prevBrand = false; continue; }
      if (!RE_LATIN_APOS.test(t) || KEEP_RE.test(t) || nxt === "(") {
        if (t === "." && (i === toks.length - 1 || /^[A-Z]/.test(toks[i + 1] || ""))) slots.push(["fix", "\u0964"]); else slots.push(["fix", t]);
        src.push(RE_DEVA.test(t) ? "devanagari" : KEEP_RE.test(t) ? "keep" : "punct"); prevBrand = false; continue;
      }
      const isBrand = BRANDS.has(low) || (prevBrand && /^[A-Z]/.test(t)); prevBrand = isBrand;
      if (policy === "strict" && isBrand) { slots.push(["fix", t]); src.push("brand"); continue; }
      if (mode === "natural" && tag === "EN" && this.natural.has(low)) { slots.push(["fix", this.natural.get(low)]); src.push("glossary"); continue; }
      if (isUpper(t) && t.length >= 2 && t.length <= 5 && !this.loan.has(low)) { slots.push(["fix", [...low].map((c) => LETTERS_H[c]).join("")]); src.push("acronym"); continue; }
      if ((tag === "EN" || isBrand) && this.loan.has(low)) { slots.push(["fix", this.loan.get(low)]); src.push("loanword"); continue; }
      slots.push(["x", t]); src.push("model");
    }
    const { out, lat } = this.decodeSlots(slots, context);
    let output = "", pos = 0; spans.forEach(([a, b], i) => { output += text.slice(pos, a) + out[i]; pos = b; }); output = (output + text.slice(pos)).trim();
    const tokens = spans.map(([a, b, t], i) => {
      let cands = [];
      if (slots[i][0] === "x") {
        const mx = lat[i][0] ? lat[i][0][1] : 0;
        cands = lat[i].slice(0, k).map(([s, v]) => ({ text: s, score: Math.exp(v - mx) }));
      } else if (RE_LATIN_APOS.test(t) && !KEEP_RE.test(t)) {
        cands = [{ text: out[i], score: 1 }];
        for (const c of this.word(t, k)) if (c.text !== out[i]) cands.push({ text: c.text, score: null });
        if (out[i] !== t) cands.push({ text: t, score: null });
        cands = cands.slice(0, k);
      }
      const isW = RE_LATIN_APOS.test(t) || RE_DEVA.test(t);
      return { text: t, start: a, end: b, output: out[i], lang: isW ? tags[i] : "OTHER", source: src[i], candidates: cands };
    });
    let sentence = null; if (this.lid && toks.length) try { sentence = this.lid.mode(toks); } catch { sentence = null; }
    return { output, tokens, sentence, ms: now() - t0 };
  }
}

/** Node helper: load a bundle from a local directory. */
export async function loadFromDir(dir, opts = {}) {
  const fs = await import("node:fs/promises"), path = await import("node:path");
  const f = async (u) => { try { const b = await fs.readFile(path.resolve(u)); return new Response(b); } catch { return new Response(null, { status: 404 }); } };
  return BhashaCore.load(dir, { fetch: f, cache: false, ...opts });
}
export { BhashaCore as AksharaLP };
export default BhashaCore;
