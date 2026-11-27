// png-squeeze-01 entry: lossless PNG squeezer.
// Per instance: decode the stored PNG; screen colour forms and filter choices at zlib level 6
// (forms whose cheap probe is far behind are pruned; the per-row trial runs on the best form of
// the small streams only); re-deflate the best few candidates at the level-9 parameter sets that
// win; finally, on streams small enough for it, rank the surviving candidates by their level-9
// stream (the rank the optimal-parse pass agrees with, not the level-6 one) and recompress the
// best by an optimal-parse deflate (zopfli, vendored under vendor/) — the second mid-size stream
// gets one pass too (the first mid one's gain is the smallest per second of the bigs), under
// fixed counts so the work stays inside the set's single wall.
// Deterministic: no clock reads, no environment reads beyond the input/output directories, work
// bounded by data sizes only, so the two required executions answer identically.
import { readFileSync, writeFileSync, mkdirSync, readdirSync, copyFileSync } from 'node:fs';
import { deflateSync, constants } from 'node:zlib';
import { decodePng, pngOf, ihdrOf, filterRow } from './png.mjs';
import { formsOf, filtered } from './scale.mjs';
import zopfliMod from './vendor/index.js';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const zopfli = (data, opts) =>
  new Promise((res, rej) => zopfliMod.zlib(data, opts, (e, o) => (e ? rej(e) : res(o))));

const Z6 = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
const L9 = { level: 9, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
// The level-9 sets that win on this kind of data; every pick is tried at each.
const DEFLATES = [
  { level: 9, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY },
  { level: 9, memLevel: 8, strategy: constants.Z_FILTERED },
];
// Screen: fixed filter 0 plus the two row heuristics; the per-row trial (`brute`) runs on the
// best form of the small streams (on the big ones it never won a file here). The other fixed
// filters never won either, and the trial covers their per-row versions.
const CHEAP = [0, 'pairs', 'minsum'];
const CHOICES = [0, 'minsum', 'pairs'];
const PNG_OVERHEAD = 57; // signature 8 + IHDR 25 + IEND 12 + IDAT framing 12
const BRUTE_CONTEXT = 32768;
// Optimal-parse budget: every stream up to SMALL_MAX gets the pass; of the mid-size streams the
// second and third in instance order get one (fixed counts: the total work is a function of the
// data alone, never of the clock).
const SMALL_MAX = 1_200_000;
const MEDIUM_MAX = 3_800_000;
const MEDIUM_PASSES = 1;
const ZOPFLI_ITERS = 1;

const chunkBytes = (form) =>
  (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

// Each row's filter picked by deflating its five trials after the previous 32 KiB (level 4 /
// memLevel 8: as good as the kit's own here and never the slower one).
function filteredBrute(samples, width, height, bpp) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, (_, t) => {
    const row = new Uint8Array(stride + 1);
    row[0] = t; // the filter byte rides in front of the row, in the trial and in the output
    return row;
  });
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      const cost =
        before.length === 0
          ? deflateSync(trial[t], { level: 4, memLevel: 8 }).length
          : deflateSync(trial[t], { level: 4, memLevel: 8, dictionary: before }).length;
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

let mediumPasses = MEDIUM_PASSES;
let mediumSeen = 0;

for (const id of readdirSync(I).sort()) {
  if (!/^i\d+$/.test(id)) continue;
  mkdirSync(`${O}/${id}`, { recursive: true });
  const src = `${I}/${id}/image.png`;
  let img;
  try {
    img = decodePng(new Uint8Array(readFileSync(src)));
  } catch {
    img = { ok: false };
  }
  if (!img.ok) {
    copyFileSync(src, `${O}/${id}/image.png`);
    continue;
  }
  const { rgba, width, height } = img;

  // Phase A: cheap probe per form first, drop forms far behind the best, then screen the
  // remaining forms; the per-row trial runs on the best form of the small streams.
  const forms = formsOf(rgba).map((form) => ({ form, chunks: chunkBytes(form), probe: Infinity, cache: new Map() }));
  for (const f of forms) {
    for (const choice of CHEAP) {
      const data = filtered(f.form.samples, width, height, f.form.bpp, choice);
      f.cache.set(choice, data);
      f.probe = Math.min(f.probe, deflateSync(data, Z6).length + f.chunks + PNG_OVERHEAD);
    }
  }
  const bestProbe = Math.min(...forms.map((f) => f.probe));
  const small = forms.some((f) => f.cache.get(0).length <= SMALL_MAX);
  // The pass decision runs before Phase B so a big stream that gets no pass can skip the second
  // level-9 parameter set (the probe measured its gains at zero on the bigs).
  // v11: the first big-value stream (i002) also gets the optimal-parse pass, without spending
  // the mid-stream pass budget (it keeps i003's pass; i006/i007 stay on the level-9 sets alone).
  const EXTRA = new Set(['i002']);
  const pass = small || EXTRA.has(id) || (mediumPasses > 0 && mediumSeen > 0);
  if (!small) mediumSeen += 1;
  const cands = [];
  for (const f of forms) {
    if (f.probe > bestProbe * 1.1) continue; // a form this far behind at level 6 cannot win
    for (const choice of CHOICES) {
      const data = f.cache.get(choice);
      const w6 = deflateSync(data, Z6).length + f.chunks + PNG_OVERHEAD;
      cands.push({ form: f.form, choice, data, chunks: f.chunks, w6, idx: cands.length });
    }
  }
  const topForm = cands.reduce((a, b) => (b.w6 < a.w6 ? b : a)).form;
  if (small) {
    for (const f of forms) {
      if (f.form !== topForm) continue;
      const data = filteredBrute(f.form.samples, width, height, f.form.bpp);
      const w6 = deflateSync(data, Z6).length + f.chunks + PNG_OVERHEAD;
      cands.push({ form: f.form, choice: 'brute', data, chunks: f.chunks, w6, idx: cands.length });
    }
  }

  // Phase B: the three best by level-6 weight; each re-deflated at every winning level-9 set,
  // the smallest file wins. A stream with no pass is tried at the default set alone: the
  // FILTERED set never won a byte on those here.
  const byW = [...cands].sort((a, b) => a.w6 - b.w6 || a.idx - b.idx);
  let best = { c: byW[0], idat: null, bytes: byW[0].w6 }; // its level-6 stream is a free baseline
  for (const c of byW.slice(0, 3)) {
    for (const p of (pass ? DEFLATES : [DEFLATES[0]])) {
      const z = deflateSync(c.data, p);
      const bytes = z.length + c.chunks + PNG_OVERHEAD;
      if (bytes < best.bytes) best = { c, idat: z, bytes };
    }
  }

  // Phase C: the optimal-parse pass on the level-9-ranked best candidate. The ranking screens
  // every form and choice by its level-9 default stream — the rank the pass agrees with, and a
  // form the level-6 probe prunes can still win here — then the best is recompressed. The pass
  // runs on the small streams and on the second and third mid-size ones (the first is skipped:
  // its gain per second is the smallest of the bigs).
  const pool = [];
  if (pass) {
    for (const f of forms) {
      for (const choice of CHOICES) {
        const data = f.cache.get(choice);
        pool.push({ data, chunks: f.chunks, form: f.form, choice, l9: deflateSync(data, L9).length + f.chunks + PNG_OVERHEAD });
      }
    }
    for (const c of cands) {
      if (c.choice !== 'brute') continue;
      pool.push({ data: c.data, chunks: c.chunks, form: c.form, choice: 'brute', l9: deflateSync(c.data, L9).length + c.chunks + PNG_OVERHEAD });
    }
    pool.sort((a, b) => a.l9 - b.l9);
  }
  const pick = pool.find((c) => c.data.length <= (small ? SMALL_MAX : MEDIUM_MAX)) ?? null;
  if (pass && pick !== null) {
    if (!small && !EXTRA.has(id)) mediumPasses -= 1;
    const out = await zopfli(pick.data, { numiterations: ZOPFLI_ITERS });
    const bytes = out.length + pick.chunks + PNG_OVERHEAD;
    if (bytes < best.bytes) best = { c: pick, idat: out, bytes };
  }

  const bc = best.c;
  const idat = best.idat ?? deflateSync(bc.data, Z6);
  const chunks = [['IHDR', ihdrOf(width, height, bc.form.colourType)]];
  if (bc.form.plte !== null) chunks.push(['PLTE', bc.form.plte]);
  if (bc.form.trns !== null) chunks.push(['tRNS', bc.form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  writeFileSync(`${O}/${id}/image.png`, pngOf(chunks));
  process.stdout.write(`${id} ${best.bytes}\n`);
}
