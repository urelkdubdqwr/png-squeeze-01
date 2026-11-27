// png-squeeze-01 entry: lossless PNG squeezer.
// Per instance: decode the stored PNG; screen colour forms and filter choices at zlib level 6
// (forms whose cheap probe is far behind are pruned, the per-row trial runs on the best form
// only); re-deflate the best few candidates at the level-9 parameter sets that win; finally the
// winning stream of each small instance is recompressed by an optimal-parsing deflate (zopfli,
// vendored under vendor/), under a fixed per-instance size gate and a fixed total work budget.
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
// The level-9 sets that win on this kind of data; every pick is tried at each.
const DEFLATES = [
  { level: 9, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY },
  { level: 9, memLevel: 8, strategy: constants.Z_FILTERED },
];
// Screen: fixed filter 0 plus the two row heuristics; the per-row trial (`brute`) runs on the
// form the screen likes best. The other fixed filters never won a file here, and the trial
// covers their per-row versions.
const CHEAP = [0, 'pairs', 'minsum'];
const CHOICES = [0, 'minsum', 'pairs'];
const PNG_OVERHEAD = 57; // signature 8 + IHDR 25 + IEND 12 + IDAT framing 12
const BRUTE_CONTEXT = 32768;
// Optimal-parse work budget: only streams this small are recompressed, and the sum of their
// sizes is capped, so the pass always fits the set's single wall.
const ZOPFLI_MAX_RAW = 1_200_000;
const ZOPFLI_ITERS = 1;
const ZOPFLI_WORK_CAP = 5_000_000;

const chunkBytes = (form) =>
  (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

// Each row's filter picked by deflating its five trials after the previous 32 KiB (the kit's
// brute at level 4 / memLevel 8: as good as the kit's own here and never the slower one).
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

let zopfliWork = 0;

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
  // remaining forms; the per-row trial runs on the best-scoring form.
  const forms = formsOf(rgba).map((form) => ({ form, chunks: chunkBytes(form), probe: Infinity, cache: new Map() }));
  for (const f of forms) {
    for (const choice of CHEAP) {
      const data = filtered(f.form.samples, width, height, f.form.bpp, choice);
      f.cache.set(choice, data);
      f.probe = Math.min(f.probe, deflateSync(data, Z6).length + f.chunks + PNG_OVERHEAD);
    }
  }
  const bestProbe = Math.min(...forms.map((f) => f.probe));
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
  for (const f of forms) {
    if (f.form !== topForm) continue;
    const data = filteredBrute(f.form.samples, width, height, f.form.bpp);
    const w6 = deflateSync(data, Z6).length + f.chunks + PNG_OVERHEAD;
    cands.push({ form: f.form, choice: 'brute', data, chunks: f.chunks, w6, idx: cands.length });
  }

  // Phase B: the three best by level-6 weight; each re-deflated at every winning level-9 set,
  // the smallest file wins.
  const byW = [...cands].sort((a, b) => a.w6 - b.w6 || a.idx - b.idx);
  let best = { c: byW[0], idat: null, bytes: byW[0].w6 }; // its level-6 stream is a free baseline
  for (const c of byW.slice(0, 3)) {
    for (const p of DEFLATES) {
      const z = deflateSync(c.data, p);
      const bytes = z.length + c.chunks + PNG_OVERHEAD;
      if (bytes < best.bytes) best = { c, idat: z, bytes };
    }
  }

  // Phase C: the optimal-parse pass, on the winning stream, when it fits the work budget.
  const bc = best.c;
  let idat = best.idat ?? deflateSync(bc.data, Z6);
  if (bc.data.length <= ZOPFLI_MAX_RAW && zopfliWork + bc.data.length <= ZOPFLI_WORK_CAP) {
    zopfliWork += bc.data.length;
    const out = await zopfli(bc.data, { numiterations: ZOPFLI_ITERS });
    const bytes = out.length + bc.chunks + PNG_OVERHEAD;
    if (bytes < best.bytes) {
      idat = out;
      best.bytes = bytes;
    }
  }

  const chunks = [['IHDR', ihdrOf(width, height, bc.form.colourType)]];
  if (bc.form.plte !== null) chunks.push(['PLTE', bc.form.plte]);
  if (bc.form.trns !== null) chunks.push(['tRNS', bc.form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  writeFileSync(`${O}/${id}/image.png`, pngOf(chunks));
  process.stdout.write(`${id} ${best.bytes}\n`);
}
