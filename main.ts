// png-squeeze: a lossless PNG re-encoder (own implementation, Node stdlib only).
// Pipeline per instance: decode the stored RGBA PNG, analyse it, screen candidate
// forms (palette / grey / grey+alpha / RGB / RGBA, tRNS key) x per-row filter choices
// (fixed / minsum / pairs / brute-force) with zlib, then re-encode the best filtered
// candidate with an own optimal-parse DEFLATE (LZ77 hash chains + DP optimal parse
// with iterative Huffman lengths) when it beats zlib-9, and write the smallest PNG.
// Deterministic: fixed iteration counts, fixed block sizes, no clock or environment
// reads as a source of variation; two runs on one set write identical bytes.
// zdeflate.mjs — own optimal-parse DEFLATE encoder (zopfli-style), Node stdlib only.
// LZ77 hash-chain matcher + dynamic-programming optimal parse with iterative Huffman
// length refinement, dynamic-Huffman blocks (fixed-Huffman fallback per block).
// Deterministic: fixed block size, fixed iteration counts, no clock reads.

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
// Length-code boundaries worth trying in the DP (code bases >= 4 plus 258).
const LEN_TRY = [4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const OPTS = { maxChain: 32, niceLen: 128, minMatch: 4, block: 131072, iters: 2 };

const LEN_SYM_TABLE = (() => {
  const t = new Uint8Array(259);
  for (let len = 3; len <= 258; len++) {
    // Length 258 is symbol 285 alone (RFC 1951): symbol 284 covers 227-257 only,
    // even though its 5 extra bits could express 258.
    if (len === 258) { t[len] = 28; continue; }
    let s = 0;
    for (; s < 29; s++) {
      const max = LEN_BASE[s] + (LEN_EXTRA[s] === 0 ? 0 : (1 << LEN_EXTRA[s]) - 1);
      if (len <= max) break;
    }
    t[len] = Math.min(s, 28);
  }
  return t;
})();
const DIST_SYM_TABLE = (() => {
  const t = new Uint8Array(32769);
  for (let d = 1; d <= 32768; d++) {
    let s = 0;
    for (; s < 30; s++) {
      const max = DIST_BASE[s] + (DIST_EXTRA[s] === 0 ? 0 : (1 << DIST_EXTRA[s]) - 1);
      if (d <= max) break;
    }
    t[d] = Math.min(s, 29);
  }
  return t;
})();
function lenSym(len) { return LEN_SYM_TABLE[len]; }
function distSym(d) { return DIST_SYM_TABLE[d]; }

function adler32(bytes) {
  let a = 1, b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---------- Huffman lengths (heap + zlib-style overflow fix) ----------
function huffmanLengths(freqs, maxBits) {
  const n = freqs.length;
  const lens = new Uint8Array(n);
  const used = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) used.push(i);
  if (used.length === 0) return lens;
  if (used.length === 1) { lens[used[0]] = 1; return lens; }
  // Heap of [freq, symbol-or-node]. Nodes are negative ids into `nodes`.
  const nodes = []; // {freq, left, right} left/right: >=0 symbol, <0 node index encoded as ~idx
  const heap = [];
  const push = (f, v) => {
    heap.push([f, v]);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p][0] <= heap[i][0]) break;
      const t = heap[p]; heap[p] = heap[i]; heap[i] = t; i = p;
    }
  };
  const pop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1, r = l + 1;
        let m = i;
        if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
        if (r < heap.length && heap[r][0] < heap[m][0]) m = r;
        if (m === i) break;
        const t = heap[m]; heap[m] = heap[i]; heap[i] = t; i = m;
      }
    }
    return top;
  };
  for (const s of used) push(freqs[s], s);
  while (heap.length > 1) {
    const a = pop(), b = pop();
    const id = nodes.length;
    nodes.push({ f: a[0] + b[0], l: a[1], r: b[1] });
    push(a[0] + b[0], ~id);
  }
  const root = pop()[1];
  const walk = (v, d) => {
    if (v >= 0) { lens[v] = d; return; }
    const nd = nodes[~v];
    walk(nd.l, d + 1);
    walk(nd.r, d + 1);
  };
  walk(root, 0);
  // Limit lengths to maxBits (zlib gen_bitlen overflow fix).
  const blCount = new Int32Array(64);
  let overflow = 0;
  for (let i = 0; i < n; i++) {
    const l = lens[i];
    if (l > 0) {
      if (l > maxBits) overflow++;
      else blCount[l]++;
    }
  }
  if (overflow > 0) {
    // Count the over-long leaves at maxBits for the fix loop, as zlib does.
    for (let i = 0; i < n; i++) if (lens[i] > maxBits) blCount[maxBits]++;
    do {
      let bits = maxBits - 1;
      while (blCount[bits] === 0) bits--;
      blCount[bits]--;
      blCount[bits + 1] += 2;
      blCount[maxBits]--;
      overflow -= 2;
    } while (overflow > 0);
    // Reassign: shortest lengths to the most frequent symbols.
    const order = used.slice().sort((a, b) => freqs[b] - freqs[a] || a - b);
    let k = 0;
    for (let bits = 1; bits <= maxBits; bits++) {
      for (let j = 0; j < blCount[bits]; j++) lens[order[k++]] = bits;
    }
    for (; k < order.length; k++) lens[order[k]] = 0;
  }
  return lens;
}

function codesFromLengths(lens) {
  const maxBits = Math.max(0, ...lens);
  const blCount = new Int32Array(maxBits + 1);
  for (let i = 0; i < lens.length; i++) if (lens[i] > 0) blCount[lens[i]]++;
  const nextCode = new Int32Array(maxBits + 2);
  let code = 0;
  for (let b = 1; b <= maxBits; b++) { code = (code + blCount[b - 1]) << 1; nextCode[b] = code; }
  const codes = new Int32Array(lens.length);
  for (let i = 0; i < lens.length; i++) {
    const l = lens[i];
    if (l > 0) codes[i] = nextCode[l]++;
  }
  return { codes, maxBits };
}
function reverseBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>>= 1; }
  return r;
}

// ---------- Bit writer (LSB-first). One writer per whole stream: DEFLATE blocks are
// NOT byte-aligned, so blocks must share the bit accumulator. ----------
class BitWriter {
  constructor() { this.bytes = []; this.acc = 0; this.nbits = 0; }
  write(code, len) {
    this.acc |= code << this.nbits;
    this.nbits += len;
    while (this.nbits >= 8) { this.bytes.push(this.acc & 0xff); this.acc >>>= 8; this.nbits -= 8; }
  }
  writeRev(code, len) { this.write(reverseBits(code, len), len); }
  flush() { if (this.nbits > 0) { this.bytes.push(this.acc & 0xff); this.acc = 0; this.nbits = 0; } }
  toUint8() { this.flush(); return Uint8Array.from(this.bytes); }
}

// ---------- Matcher: longest match + distance at every position of a block ----------
// Also the longest match at a near distance (<= NEAR_DIST): the DP tries both, since
// a slightly shorter near match is often cheaper than the longest far one.
const NEAR_DIST = 512;
const HASH_BITS = 18;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
function findMatches(data, start, end, matchLen, matchDist, nearLen, nearDist) {
  const n = end - start;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  // Multiplicative hash on the 3-byte sequence, high bits (Knuth): spreads the
  // 24-bit value over the table so a short chain still sees the good candidates.
  const hashAt = (p) => {
    const x = (data[start + p] << 16) | (data[start + p + 1] << 8) | data[start + p + 2];
    return (Math.imul(x, 2654435761) >>> 14) & HASH_MASK;
  };
  for (let i = 0; i < n; i++) {
    matchLen[i] = 0; matchDist[i] = 0;
    if (i + 3 > n) continue;
    const h = hashAt(i);
    let cand = head[h];
    let bestLen = 0, bestDist = 0, nearBestLen = 0, nearBestDist = 0;
    let chain = 0;
    while (cand >= 0 && chain < OPTS.maxChain) {
      const dist = i - cand;
      if (dist > 32768) break;
      // Quick check on the byte past the current best, then full compare.
      let len = 0;
      const maxLen = Math.min(258, n - i);
      if (bestLen < maxLen && data[start + cand + bestLen] === data[start + i + bestLen]) {
        while (len < maxLen && data[start + cand + len] === data[start + i + len]) len++;
      }
      if (len > bestLen) {
        bestLen = len; bestDist = dist;
        if (len >= OPTS.niceLen || len === maxLen) {
          if (dist <= NEAR_DIST && len > nearBestLen) { nearBestLen = len; nearBestDist = dist; }
          break;
        }
      }
      if (dist <= NEAR_DIST && len > nearBestLen) { nearBestLen = len; nearBestDist = dist; }
      cand = prev[cand];
      chain++;
    }
    if (bestLen >= 3) { matchLen[i] = bestLen; matchDist[i] = bestDist; }
    if (nearBestLen >= 3 && nearBestDist !== bestDist) { nearLen[i] = nearBestLen; nearDist[i] = nearBestDist; }
    prev[i] = head[h];
    head[h] = i;
  }
}

// ---------- Optimal parse (DP) of one block ----------
// `matches` are the findMatches arrays for this block (computed once, reused).
function optimalParse(data, start, end, litCost, lenCost, distCost, matches) {
  const n = end - start;
  const { matchLen, matchDist, nearLen, nearDist } = matches;
  const INF = 1e18;
  const cost = new Float64Array(n + 1).fill(INF);
  const backLen = new Int32Array(n + 1); // 0 = literal, else match length
  const backDist = new Int32Array(n + 1);
  cost[0] = 0;
  for (let i = 0; i < n; i++) {
    const ci = cost[i];
    if (ci === INF) continue;
    // Literal
    const lc = ci + litCost[data[start + i]];
    if (lc < cost[i + 1]) { cost[i + 1] = lc; backLen[i + 1] = 0; }
    // Match: try the longest match and the best near match (if different).
    for (let c = 0; c < 2; c++) {
      const ml = c === 0 ? matchLen[i] : nearLen[i];
      const d = c === 0 ? matchDist[i] : nearDist[i];
      if (ml < OPTS.minMatch || d === 0) continue;
      const ds = distSym(d);
      const dc = distCost[ds] + DIST_EXTRA[ds];
      let prevSym = -1;
      for (let t = 0; t < LEN_TRY.length; t++) {
        const L = LEN_TRY[t];
        if (L > ml) break;
        const s = lenSym(L);
        if (s === prevSym) continue;
        prevSym = s;
        const mc = ci + lenCost[s] + LEN_EXTRA[s] + dc;
        if (mc < cost[i + L]) { cost[i + L] = mc; backLen[i + L] = L; backDist[i + L] = d; }
      }
      if (!LEN_TRY.includes(ml)) {
        const s = lenSym(ml);
        const mc = ci + lenCost[s] + LEN_EXTRA[s] + dc;
        if (mc < cost[i + ml]) { cost[i + ml] = mc; backLen[i + ml] = ml; backDist[i + ml] = d; }
      }
    }
  }
  // Backtrack into a symbol sequence.
  const ops = [];
  let i = n;
  while (i > 0) {
    const L = backLen[i];
    if (L === 0) { ops.push({ lit: data[start + i - 1] }); i -= 1; }
    else { ops.push({ len: L, dist: backDist[i] }); i -= L; }
  }
  ops.reverse();
  return ops;
}

function statsOf(ops) {
  const litFreq = new Int32Array(286);
  const distFreq = new Int32Array(30);
  for (const op of ops) {
    if (op.lit !== undefined) litFreq[op.lit]++;
    else { litFreq[257 + lenSym(op.len)]++; distFreq[distSym(op.dist)]++; }
  }
  litFreq[256] = 1; // end of block
  return { litFreq, distFreq };
}
function costsFromLengths(lens) {
  const c = new Float64Array(lens.length);
  for (let i = 0; i < lens.length; i++) c[i] = lens[i] === 0 ? 1e9 : lens[i];
  return c;
}
const FIXED_LIT_LENS = (() => {
  // The fixed literal/length alphabet has 288 symbols (0-287); symbols 286-287
  // never occur but their 8-bit lengths shift the 9-bit codes to start at 400.
  const l = new Uint8Array(288);
  for (let i = 0; i < 144; i++) l[i] = 8;
  for (let i = 144; i < 256; i++) l[i] = 9;
  for (let i = 256; i < 280; i++) l[i] = 7;
  for (let i = 280; i < 288; i++) l[i] = 8;
  return l;
})();
const FIXED_DIST_LENS = new Uint8Array(30).fill(5);

// RLE the lit/dist code lengths into code-length tokens + the CL code lengths.
function rleTokens(all) {
  const tokens = [];
  let i = 0;
  while (i < all.length) {
    const v = all[i];
    let run = 1;
    while (i + run < all.length && all[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); tokens.push({ sym: 18, extra: take - 11, nbits: 7 }); r -= take; }
      if (r >= 3) { tokens.push({ sym: 17, extra: r - 3, nbits: 3 }); r = 0; }
      while (r > 0) { tokens.push({ sym: 0 }); r--; }
    } else {
      tokens.push({ sym: v });
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); tokens.push({ sym: 16, extra: take - 3, nbits: 2 }); r -= take; }
      while (r > 0) { tokens.push({ sym: v }); r--; }
    }
    i += run;
  }
  const clFreq = new Int32Array(19);
  for (const t of tokens) clFreq[t.sym]++;
  return { tokens, clLens: huffmanLengths(clFreq, 7) };
}
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function opsBits(ops, litLens, distLens) {
  let bits = litLens[256]; // end of block
  for (const op of ops) {
    if (op.lit !== undefined) bits += litLens[op.lit];
    else {
      const s = lenSym(op.len);
      bits += litLens[257 + s] + LEN_EXTRA[s];
      const ds = distSym(op.dist);
      bits += distLens[ds] + DIST_EXTRA[ds];
    }
  }
  return bits;
}
function dynamicInfo(litLens, distLens) {
  let hlit = 286, hdist = 30;
  while (hlit > 257 && litLens[hlit - 1] === 0) hlit--;
  while (hdist > 1 && distLens[hdist - 1] === 0) hdist--;
  const all = new Uint8Array(hlit + hdist);
  all.set(litLens.subarray(0, hlit), 0);
  all.set(distLens.subarray(0, hdist), hlit);
  const { tokens, clLens } = rleTokens(all);
  let hclen = 19;
  while (hclen > 4 && clLens[CL_ORDER[hclen - 1]] === 0) hclen--;
  let headerBits = 3 + 5 + 5 + 4 + hclen * 3;
  for (const t of tokens) headerBits += clLens[t.sym] + (t.nbits || 0);
  return { hlit, hdist, hclen, tokens, clLens, headerBits };
}

// Emit one block into the shared bit writer.
function emitBlock(bw, ops, isLast, litLens, distLens, fixed, info) {
  bw.write(isLast ? 1 : 0, 1);
  if (fixed) {
    bw.write(1, 2); // BTYPE 01
    const { codes: lc } = codesFromLengths(FIXED_LIT_LENS);
    const { codes: dc } = codesFromLengths(FIXED_DIST_LENS);
    for (const op of ops) {
      if (op.lit !== undefined) bw.writeRev(lc[op.lit], FIXED_LIT_LENS[op.lit]);
      else {
        const s = lenSym(op.len);
        bw.writeRev(lc[257 + s], FIXED_LIT_LENS[257 + s]);
        if (LEN_EXTRA[s] > 0) bw.write(op.len - LEN_BASE[s], LEN_EXTRA[s]);
        const ds = distSym(op.dist);
        bw.writeRev(dc[ds], 5);
        if (DIST_EXTRA[ds] > 0) bw.write(op.dist - DIST_BASE[ds], DIST_EXTRA[ds]);
      }
    }
    bw.writeRev(lc[256], FIXED_LIT_LENS[256]);
    return;
  }
  bw.write(2, 2); // BTYPE 10
  bw.write(info.hlit - 257, 5);
  bw.write(info.hdist - 1, 5);
  bw.write(info.hclen - 4, 4);
  for (let k = 0; k < info.hclen; k++) bw.write(info.clLens[CL_ORDER[k]], 3);
  const { codes: clCodes } = codesFromLengths(info.clLens);
  for (const t of info.tokens) {
    bw.writeRev(clCodes[t.sym], info.clLens[t.sym]);
    if (t.nbits) bw.write(t.extra, t.nbits);
  }
  const { codes: lc } = codesFromLengths(litLens);
  const { codes: dc } = codesFromLengths(distLens);
  for (const op of ops) {
    if (op.lit !== undefined) bw.writeRev(lc[op.lit], litLens[op.lit]);
    else {
      const s = lenSym(op.len);
      bw.writeRev(lc[257 + s], litLens[257 + s]);
      if (LEN_EXTRA[s] > 0) bw.write(op.len - LEN_BASE[s], LEN_EXTRA[s]);
      const ds = distSym(op.dist);
      bw.writeRev(dc[ds], distLens[ds]);
      if (DIST_EXTRA[ds] > 0) bw.write(op.dist - DIST_BASE[ds], DIST_EXTRA[ds]);
    }
  }
  bw.writeRev(lc[256], litLens[256]);
}

function fixDistLens(distLens) {
  let nd = 0, onlyDist = -1;
  for (let i = 0; i < 30; i++) if (distLens[i] > 0) { nd++; onlyDist = i; }
  if (nd === 1) {
    const other = onlyDist === 0 ? 1 : 0;
    distLens[onlyDist] = 1; distLens[other] = 1;
  } else if (nd === 0) {
    distLens[0] = 1; distLens[1] = 1;
  }
  return distLens;
}

// One block: iterate DP twice (fixed costs, then refined lengths), emit smaller of dynamic/fixed.
function deflateBlock(data, start, end, isLast, bw) {
  const n = end - start;
  const matches = {
    matchLen: new Int32Array(n), matchDist: new Int32Array(n),
    nearLen: new Int32Array(n), nearDist: new Int32Array(n),
  };
  findMatches(data, start, end, matches.matchLen, matches.matchDist, matches.nearLen, matches.nearDist);
  // Iteration 1: fixed-Huffman costs.
  let litCost = costsFromLengths(FIXED_LIT_LENS);
  let distCost = costsFromLengths(FIXED_DIST_LENS);
  let lenCost = litCost.subarray(257, 286);
  let ops = optimalParse(data, start, end, litCost, lenCost, distCost, matches);
  let litLens, distLens;
  for (let it = 1; it < OPTS.iters; it++) {
    const st = statsOf(ops);
    litLens = huffmanLengths(st.litFreq, 15);
    distLens = fixDistLens(huffmanLengths(st.distFreq, 15));
    litCost = costsFromLengths(litLens);
    distCost = costsFromLengths(distLens);
    lenCost = litCost.subarray(257, 286);
    ops = optimalParse(data, start, end, litCost, lenCost, distCost, matches);
  }
  const st2 = statsOf(ops);
  litLens = huffmanLengths(st2.litFreq, 15);
  distLens = fixDistLens(huffmanLengths(st2.distFreq, 15));
  // Size both forms arithmetically (no separate bit writers: blocks share one bit stream).
  const info = dynamicInfo(litLens, distLens);
  const dynBits = info.headerBits + opsBits(ops, litLens, distLens);
  const fixBits = 3 + opsBits(ops, FIXED_LIT_LENS, FIXED_DIST_LENS);
  if (dynBits <= fixBits) emitBlock(bw, ops, isLast, litLens, distLens, false, info);
  else emitBlock(bw, ops, isLast, null, null, true, null);
}

function deflateOptimal(data) {
  const bw = new BitWriter();
  const nblocks = Math.max(1, Math.ceil(data.length / OPTS.block));
  for (let b = 0; b < nblocks; b++) {
    const s = b * OPTS.block, e = Math.min(data.length, s + OPTS.block);
    deflateBlock(data, s, e, b === nblocks - 1, bw);
  }
  bw.flush();
  const body = bw.toUint8();
  const out = new Uint8Array(2 + body.length + 4);
  out[0] = 0x78; out[1] = 0x9c;
  out.set(body, 2);
  const a = adler32(data);
  const at = 2 + body.length;
  out[at] = (a >>> 24) & 0xff; out[at + 1] = (a >>> 16) & 0xff; out[at + 2] = (a >>> 8) & 0xff; out[at + 3] = a & 0xff;
  return out;
}

// squeeze.mjs — lossless PNG re-encoder (own implementation, Node stdlib only).
// Pipeline: decode input PNG -> analyse -> candidate forms (palette / grey / RGB / RGBA,
// tRNS key) x filter choices (fixed / minsum / pairs / brute-force per row) -> screen with
// zlib -> write smallest as PNG (IHDR, PLTE?, tRNS?, IDAT, IEND).
// v1: screening at zlib level 6, final at level 9. v2 adds an own optimal-parse DEFLATE.
import { inflateSync, deflateSync, constants as zc } from 'node:zlib';
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
OPTS.maxChain = 64;
OPTS.minMatch = 3;
OPTS.iters = 2;
// The own optimal-parse DEFLATE only ever beats zlib-9 on filtered data (filter 2/3/4,
// minsum, pairs, brute); on unfiltered rows (filter 0/1) zlib-9 wins outright, so the
// optimal run is skipped there entirely — a work-based (deterministic) time cut.
const FILTERED_CHOICE = new Set([2, 3, 4, 'minsum', 'pairs', 'brute']);

// ---------- CRC-32 (PNG) ----------
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();
function crc32(bytes, start = 0, end = bytes.length) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
const ascii = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));
function pngOf(chunks) {
  let size = 8;
  for (const [, d] of chunks) size += 12 + d.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set([137, 80, 78, 71, 13, 10, 26, 10], 0);
  let at = 8;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}
function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  new DataView(d.buffer).setUint32(0, width);
  new DataView(d.buffer).setUint32(4, height);
  d[8] = 8; d[9] = colourType;
  return d;
}

// ---------- PNG filters ----------
function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}
function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) { out.set(cur); return; }
  if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}
function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) { const v = row[i]; s += v < 128 ? v : 256 - v; }
  return s;
}

// ---------- PNG decode (own) ----------
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
function decodePng(bytes) {
  const sig = [137, 80, 78, 71, 13, 10, 26, 10];
  if (bytes.length < 8 || sig.some((b, i) => bytes[i] !== b)) throw new Error('bad signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8, header = null, palette = null, trns = null;
  const idat = [];
  let ended = false;
  while (at < bytes.length) {
    if (ended) throw new Error('bytes after IEND');
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) throw new Error('CRC fail ' + type);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), depth: data[8], colourType: data[9], interlace: data[12] };
      if (header.depth !== 8 || header.interlace !== 0) throw new Error('unsupported IHDR');
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') ended = true;
    else throw new Error('unexpected chunk ' + type);
  }
  if (!ended || !header || idat.length === 0) throw new Error('truncated PNG');
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  if (raw.length !== expected) throw new Error('inflate length ' + raw.length + ' != ' + expected);
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) throw new Error('bad filter ' + ft);
    const src = y * (stride + 1) + 1, o = y * stride, p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    else if (ft === 2) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    else if (ft === 3) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    else for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? samples[o + i - bpp] : 0;
      const b = y > 0 ? samples[p + i] : 0;
      const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
      samples[o + i] = raw[src + i] + paeth(a, b, c);
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3]; lut[e * 4 + 1] = palette[e * 3 + 1]; lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = lut[e * 4]; rgba[d + 1] = lut[e * 4 + 1]; rgba[d + 2] = lut[e * 4 + 2]; rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

// ---------- Analysis ----------
function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true, grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  let colours = null;
  if (!many) {
    colours = [...counts.keys()].map((c) => {
      const b = new Uint8Array(Uint32Array.of(c).buffer);
      return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) };
    });
  }
  return { opaque, grey, colours };
}
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}
function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}

// ---------- Palette ----------
const lumOf = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
function paletteOrder(colours, order) {
  const transparent = colours.filter((c) => c.rgba[3] !== 255);
  const opaque = colours.filter((c) => c.rgba[3] === 255);
  const sortGroup = (group) => {
    if (order === 'luminance') return [...group].sort((x, y) => lumOf(x) - lumOf(y) || x.word - y.word);
    if (order === 'nn') {
      // Greedy nearest-neighbour chain in RGBA space, seeded by the most frequent colour.
      const rest = [...group].sort((x, y) => y.count - x.count || x.word - y.word);
      if (rest.length === 0) return rest;
      const out = [rest.shift()];
      while (rest.length > 0) {
        const last = out[out.length - 1].rgba;
        let bi = 0, bd = Infinity;
        for (let i = 0; i < rest.length; i++) {
          const r = rest[i].rgba;
          const dr = r[0] - last[0], dg = r[1] - last[1], db = r[2] - last[2], da = r[3] - last[3];
          const d = dr * dr + dg * dg + db * db + da * da * 4;
          if (d < bd) { bd = d; bi = i; }
        }
        out.push(rest.splice(bi, 1)[0]);
      }
      return out;
    }
    return [...group].sort((x, y) => y.count - x.count || x.word - y.word);
  };
  // Transparent entries first (keeps tRNS short), each group ordered by `order`.
  return [...sortGroup(transparent), ...sortGroup(opaque)];
}
function paletteForm(rgba, colours, order) {
  const entries = paletteOrder(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0]; plte[i * 3 + 1] = c.rgba[1]; plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { plte, trns, indices };
}

// ---------- Filtering ----------
const BRUTE_CONTEXT = 32768;
function pairsOf(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) { seen[pair] = stamp; n++; }
  }
  return n;
}
function filtered(samples, width, height, bpp, choice, raw = new Uint8Array(height * (width * bpp + 1))) {
  const stride = width * bpp;
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride + 1));
  for (let t = 0; t < 5; t++) trial[t][0] = t;
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0, best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      else cost = deflateSync(trial[t], before.length === 0 ? { level: 4, memLevel: 9 } : { level: 4, memLevel: 9, dictionary: before }).length;
      if (cost < best) { best = cost; type = t; }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

// ---------- Forms + screen ----------
const Z6 = { level: 6, memLevel: 8 };
const Z9 = { level: 9, memLevel: 9 };
function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance', 'nn']) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters: [0, 'minsum', 'brute'], order });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct, trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: [0, 1, 2, 3, 4, 'minsum', 'pairs', 'brute'], order: null });
  return forms;
}
const chunkBytes = (form) => (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// Screen every form x filter at level 6, re-compress the best few at level 9.
// Returns { png, bytes, form, choice }.
function squeeze(rgba, width, height) {
  const forms = formsOf(rgba);
  const cands = [];
  for (const form of forms) {
    const size = height * (width * form.bpp + 1);
    const chunks = chunkBytes(form);
    for (const choice of form.filters) {
      // Fresh buffer per candidate: reusing a buffer would overwrite an earlier
      // candidate's filtered data (a palette form's indices only mean something
      // with its own palette order).
      const data = filtered(form.samples, width, height, form.bpp, choice, new Uint8Array(size));
      const zlib = deflateSync(data, Z6);
      const bytes = zlib.length + chunks + 57; // + signature, IHDR, IDAT frame, IEND
      cands.push({ form, choice, data, bytes6: bytes });
    }
  }
  cands.sort((a, b) => a.bytes6 - b.bytes6);
  // Final: zlib-9 on the best 2 distinct (form,choice) candidates, and the own
  // optimal-parse DEFLATE on exactly ONE candidate — the best FILTERED one by the
  // level-6 screen — since the optimal run only ever beats zlib-9 on filtered data
  // and one run per instance is what the 60 s wall affords. Keep the smallest stream.
  let best = null;
  let bestData = null;
  const seen = new Set();
  let tried = 0;
  for (const c of cands) {
    const k = c.form.colourType + ':' + (c.form.order || '') + ':' + String(c.choice);
    if (seen.has(k)) continue;
    seen.add(k);
    const z9 = deflateSync(c.data, Z9);
    const bytes = z9.length + chunkBytes(c.form) + 57;
    if (best === null || bytes < best.bytes) best = { form: c.form, choice: c.choice, bytes, zlib: new Uint8Array(z9.buffer, z9.byteOffset, z9.length), which: 'z9', data: c.data };
    if (++tried >= 2) break;
  }
  const bestFiltered = cands.find((c) => FILTERED_CHOICE.has(c.choice));
  if (bestFiltered) {
    // Shorter chains on the largest streams (RGBA, 3.7 MB): filtered data is local
    // enough that depth buys little there, and the 60 s wall is per whole set.
    OPTS.maxChain = bestFiltered.data.length > 3000000 ? 32 : 64;
    const opt = deflateOptimal(bestFiltered.data);
    const bytes = opt.length + chunkBytes(bestFiltered.form) + 57;
    if (bytes < best.bytes) best = { form: bestFiltered.form, choice: bestFiltered.choice, bytes, zlib: opt, which: 'opt', data: bestFiltered.data };
  }
  return { png: pngOfForm(width, height, best.form, best.zlib), bytes: best.bytes, form: best.form, choice: best.choice, data: best.data, which: best.which };
}

// ---------- Entry point (only when run directly, not when imported) ----------
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
    const r = squeeze(image.rgba, image.width, image.height);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'image.png'), r.png);
    console.error(`${id}: ct=${r.form.colourType} order=${r.form.order} filter=${r.choice} via=${r.which} bytes=${r.bytes}`);
  }
}
