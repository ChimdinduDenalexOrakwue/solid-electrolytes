import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, '..');
const STANDALONE_ROOT = path.resolve(WEB_DIR, '..');
const WORKSPACE_ROOT = path.resolve(WEB_DIR, '../solid_electrolytes');
const SRC_ROOT = fs.existsSync(path.join(STANDALONE_ROOT, 'results/screened_candidates_all_534.csv'))
  ? STANDALONE_ROOT
  : WORKSPACE_ROOT;
const SRC_RESULTS = path.join(SRC_ROOT, 'results');

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const headers = lines[0].split(',');
  return lines.slice(1).map((line) => {
    const vals = [];
    let cur = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') inQuotes = !inQuotes;
      else if (ch === ',' && !inQuotes) {
        vals.push(cur);
        cur = '';
      } else {
        cur += ch;
      }
    }
    vals.push(cur);
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = vals[idx] ?? '';
    });
    return obj;
  });
}

function approxEq(a, b, tol = 1e-3, label = '') {
  assert.ok(
    Math.abs(a - b) <= tol,
    `${label}: expected ${a} to be within ${tol} of ${b} (diff=${Math.abs(a - b)})`
  );
}

console.log('=== Solid-State Electrolytes Web App Data Fidelity & Hygiene Audit ===');

// 1. Load generated web JSON datasets
const candidates = JSON.parse(fs.readFileSync(path.join(WEB_DIR, 'src/data/candidates305.json'), 'utf8'));
const benchmarks = JSON.parse(fs.readFileSync(path.join(WEB_DIR, 'src/data/benchmarks.json'), 'utf8'));

// 2. Independently recompute the exact 305-candidate pool from screened_candidates_all_534.csv
const raw534 = parseCsv(fs.readFileSync(path.join(SRC_RESULTS, 'screened_candidates_all_534.csv'), 'utf8'));
const seenFormula = new Set();
const expectedPool = [];
for (const r of raw534) {
  const eHull = r.e_hull_ev_atom === '' ? NaN : Number(r.e_hull_ev_atom);
  const bandGap = r.band_gap_ev === '' ? NaN : Number(r.band_gap_ev);
  if (
    Number(r.in_obelix_train) === 0 &&
    Number.isFinite(eHull) && eHull <= 0.05 &&
    Number.isFinite(bandGap) && bandGap >= 2.0 &&
    Number(r.is_h2s_free) === 1 &&
    Number(r.is_nontoxic_earth_abundant) === 1 &&
    Number(r.passes_bvse_percolation) === 1 &&
    Number(r.bottleneck_r_1d_a) >= 0.22
  ) {
    if (seenFormula.has(r.reduced_composition)) continue;
    seenFormula.add(r.reduced_composition);
    expectedPool.push(r);
  }
}

assert.equal(expectedPool.length, 305, 'Source CSV must yield exactly 305 unique verified candidates');
assert.equal(candidates.length, 305, 'Embedded candidates305.json must contain exactly 305 candidates');

// Verify exact chemistry breakdown: 224 Halides, 50 Oxides, 29 Oxyhalides, 2 Borohydrides
const clsCounts = candidates.reduce((acc, c) => {
  acc[c.chemClass] = (acc[c.chemClass] || 0) + 1;
  return acc;
}, {});
assert.deepEqual(
  clsCounts,
  { halide: 224, oxide: 50, oxyhalide: 29, borohydride: 2 },
  'Exact chemistry breakdown must be 224 halides, 50 oxides, 29 oxyhalides, 2 borohydrides'
);
const n3dConnected = candidates.filter((c) => c.ea3d <= 0.85).length;
const n1dChannelOnly = candidates.filter((c) => c.ea3d > 0.85 && c.ea1d <= 0.60).length;
assert.equal(n3dConnected, 231, 'Exactly 231 candidates must pass the 3D criterion (ea3d <= 0.85 eV)');
assert.equal(n1dChannelOnly, 74, 'Exactly 74 candidates must qualify solely via the 1D channel route (ea3d > 0.85, ea1d <= 0.60)');
assert.equal(n3dConnected + n1dChannelOnly, 305, '3D-connected + 1D-channel candidates must total 305');
const nAlexandria = candidates.filter((c) => c.sourceDb === 'Alexandria_PBE').length;
assert.equal(nAlexandria, 305, 'All 305/305 retained candidates in candidates305.json must have sourceDb === Alexandria_PBE');
const nHullZeroJson = candidates.filter((c) => c.eHullEv === 0).length;
const nHullPosJson = candidates.filter((c) => c.eHullEv > 0).length;
assert.equal(nHullZeroJson, 51, 'Exactly 51 candidates in candidates305.json must have eHullEv === 0 (on the hull)');
assert.equal(nHullPosJson, 254, 'Exactly 254 candidates in candidates305.json must have eHullEv > 0 (DFT metastable)');
assert.equal(nHullZeroJson + nHullPosJson, 305, 'eHullEv === 0 (51) + eHullEv > 0 (254) must total 305');
const nHullZeroPool = expectedPool.filter((r) => Number(r.e_hull_ev_atom) === 0).length;
const nHullPosPool = expectedPool.filter((r) => Number(r.e_hull_ev_atom) > 0).length;
assert.equal(nHullZeroPool, 51, 'Exactly 51 candidates in source CSV pool must have e_hull_ev_atom === 0');
assert.equal(nHullPosPool, 254, 'Exactly 254 candidates in source CSV pool must have e_hull_ev_atom > 0');
const csv305Path = path.join(SRC_RESULTS, 'novel_nonsulfide_candidates_305.csv');
if (fs.existsSync(csv305Path)) {
  const csv305 = parseCsv(fs.readFileSync(csv305Path, 'utf8'));
  assert.equal(csv305.length, 305, 'novel_nonsulfide_candidates_305.csv must contain 305 rows');
  const nHullZeroCsv305 = csv305.filter((r) => Number(r.e_hull_ev_atom) === 0).length;
  const nHullPosCsv305 = csv305.filter((r) => Number(r.e_hull_ev_atom) > 0).length;
  assert.equal(nHullZeroCsv305, 51, 'novel_nonsulfide_candidates_305.csv must have exactly 51 rows with e_hull_ev_atom === 0');
  assert.equal(nHullPosCsv305, 254, 'novel_nonsulfide_candidates_305.csv must have exactly 254 rows with e_hull_ev_atom > 0');
}
console.log('✓ Verified exact 305-candidate count, Alexandria_PBE sourceDb (305/305), hull split (51 on hull + 254 metastable), class breakdown (224/50/29/2), and path split (231 3D-connected + 74 1D-channel)');

// 2b. Verify E_hull display precision formatting helpers across all 305 candidates (0 positive entries ever render '0.000' or '0')
const typesSrc = fs.readFileSync(path.join(WEB_DIR, 'src/data/types.ts'), 'utf8');
const hullEvMatch = typesSrc.match(/export function formatHullEv\([^)]*\):\s*string\s*\{[\s\S]*?\n\}/);
const hullMevMatch = typesSrc.match(/export function formatHullMev\([^)]*\):\s*string\s*\{[\s\S]*?\n\}/);
assert.ok(hullEvMatch, 'src/data/types.ts must export formatHullEv(ev: number): string');
assert.ok(hullMevMatch, 'src/data/types.ts must export formatHullMev(mev: number): string');
const formatHullEv = new Function(
  'ev',
  hullEvMatch[0].replace(/^export function formatHullEv\([^)]*\):\s*string\s*\{/, '').replace(/\}$/, '')
);
const formatHullMev = new Function(
  'mev',
  hullMevMatch[0].replace(/^export function formatHullMev\([^)]*\):\s*string\s*\{/, '').replace(/\}$/, '')
);
let nFmtZero = 0;
let nFmtPos = 0;
for (const c of candidates) {
  const evStr = formatHullEv(c.eHullEv);
  const mevStr = formatHullMev(c.eHullMev);
  if (c.eHullEv === 0) {
    assert.equal(evStr, '0.000', `${c.id} (eHullEv === 0) must format to '0.000'`);
    assert.equal(mevStr, '0', `${c.id} (eHullMev === 0) must format to '0'`);
    nFmtZero++;
  } else {
    assert.ok(c.eHullEv > 0 && c.eHullMev > 0, `${c.id} positive hull must have eHullEv > 0 and eHullMev > 0`);
    assert.notEqual(evStr, '0.000', `${c.id} (eHullEv=${c.eHullEv}) must NEVER format to '0.000'`);
    assert.ok(Number(evStr) > 0, `${c.id} formatted eHullEv '${evStr}' must be numerically > 0`);
    assert.notEqual(mevStr, '0', `${c.id} (eHullMev=${c.eHullMev}) must NEVER format to '0'`);
    assert.ok(Number(mevStr) > 0, `${c.id} formatted eHullMev '${mevStr}' must be numerically > 0`);
    nFmtPos++;
  }
}
assert.equal(nFmtZero, 51, 'Exactly 51 on-hull entries must format to 0.000 / 0');
assert.equal(nFmtPos, 254, 'All 254 metastable entries must format to non-zero strings');
const smallHullExpected = [
  ['alex_agm002284242', '0.00007', '0.1'],
  ['alex_agm002284267', '0.00025', '0.2'],
  ['alex_agm002284239', '0.00027', '0.3'],
  ['alex_agm003216804', '0.00028', '0.3'],
];
for (const [id, wantEv, wantMev] of smallHullExpected) {
  const row = candidates.find((c) => c.id === id);
  assert.ok(row, `Small-hull candidate ${id} must exist in candidates305.json`);
  assert.equal(formatHullEv(row.eHullEv), wantEv, `${id} formatHullEv`);
  assert.equal(formatHullMev(row.eHullMev), wantMev, `${id} formatHullMev`);
}
const inspectorSrc = fs.readFileSync(path.join(WEB_DIR, 'src/components/CrystalPercolationInspector.tsx'), 'utf8');
const scatterSrc = fs.readFileSync(path.join(WEB_DIR, 'src/components/AtlasScatterPlot.tsx'), 'utf8');
const wbSrcCheck = fs.readFileSync(path.join(WEB_DIR, 'src/components/ElectrolyteWorkbench.tsx'), 'utf8');
assert.ok(inspectorSrc.includes('formatHullEv(selected.eHullEv)'), 'CrystalPercolationInspector.tsx must format eHullEv via formatHullEv');
assert.ok(wbSrcCheck.includes('formatHullEv(selected.eHullEv)'), 'ElectrolyteWorkbench.tsx scorecard must format eHullEv via formatHullEv');
assert.ok(wbSrcCheck.includes('formatHullEv(c.eHullEv)'), 'ElectrolyteWorkbench.tsx table must format eHullEv via formatHullEv');
assert.ok(scatterSrc.includes('formatHullMev(hovered.eHullMev)'), 'AtlasScatterPlot.tsx must format eHullMev via formatHullMev');
for (const compFile of fs.readdirSync(path.join(WEB_DIR, 'src/components'))) {
  if (!compFile.endsWith('.tsx')) continue;
  const compSrc = fs.readFileSync(path.join(WEB_DIR, 'src/components', compFile), 'utf8');
  assert.ok(!/eHullEv\.toFixed\s*\(/.test(compSrc), `${compFile} must not call eHullEv.toFixed() directly (use formatHullEv)`);
  assert.ok(!/eHullMev\.toFixed\s*\(/.test(compSrc), `${compFile} must not call eHullMev.toFixed() directly (use formatHullMev)`);
}
console.log('✓ Verified E_hull display precision across all 305 candidates (51 on-hull -> 0.000/0; 254 metastable -> strictly non-zero, incl. 4 sub-0.5 meV crystals)');

// 3. Verify 1-to-1 numeric parity for EVERY ONE of the 305 candidates + authentic public/cifs/<id>.cif
const expectedById = new Map(expectedPool.map((r) => [r.id, r]));
let cifChecked = 0;
for (const c of candidates) {
  const src = expectedById.get(c.id);
  assert.ok(src, `Candidate ${c.id} missing from source 305 pool`);
  approxEq(c.ea1d, Number(src.bvse_ea_1d_ev), 1e-4, `${c.id} ea1d`);
  approxEq(c.ea2d, Number(src.bvse_ea_2d_ev), 1e-4, `${c.id} ea2d`);
  approxEq(c.ea3d, Number(src.bvse_ea_3d_ev), 1e-4, `${c.id} ea3d`);
  approxEq(c.rb3d, Number(src.bottleneck_r_3d_a), 1e-4, `${c.id} rb3d`);
  approxEq(c.eHullEv, Number(src.e_hull_ev_atom), 1e-5, `${c.id} eHullEv`);
  approxEq(c.bandGapEv, Number(src.band_gap_ev), 1e-3, `${c.id} bandGapEv`);
  approxEq(c.vRed, Number(src.v_red_vs_li), 1e-2, `${c.id} vRed`);
  approxEq(c.vOx, Number(src.v_ox_vs_li), 1e-2, `${c.id} vOx`);
  assert.equal(c.airTier, Number(src.air_stability_tier), `${c.id} airTier`);
  assert.equal(c.sourceDb, 'Alexandria_PBE', `${c.id} sourceDb must be Alexandria_PBE`);
  assert.equal(src.source_db, 'Alexandria_PBE', `${c.id} CSV source_db must be Alexandria_PBE`);
  assert.ok(c.eHullEv <= 0.05 + 1e-9, `${c.id} E_hull <= 0.05`);
  assert.ok(c.bandGapEv >= 2.0 - 1e-9, `${c.id} E_g >= 2.0`);
  assert.ok(!c.elements.some((el) => ['S', 'Se', 'Te'].includes(el)), `${c.id} strictly H2S-free`);
  assert.ok(c.cell.a > 0 && c.cell.b > 0 && c.cell.c > 0, `${c.id} valid lattice constants`);

  const pubCif = path.join(WEB_DIR, 'public/cifs', `${c.id}.cif`);
  assert.ok(fs.existsSync(pubCif), `Missing public CIF ${pubCif}`);
  cifChecked++;
}
console.log(`✓ Verified 1-to-1 numeric fidelity & authentic public CIFs across all ${cifChecked}/305 candidates`);

// 4. Verify the 7 flagship candidates from DESIGN_SPEC.md verbatim
const candById = new Map(candidates.map((c) => [c.id, c]));
const flagshipSpecs = [
  ['alex_agm003246039', 'Li₂Ta₂O₃F₆', 'oxyhalide', 152, 0.312, 0.543, 0.000, 3.81, 3, 0.80, 4.25],
  ['alex_agm003216090', 'KLi₆TaO₆', 'oxide', 166, 0.264, 0.423, 0.000, 4.39, 3, 0.80, 3.70],
  ['alex_agm071395526', 'Li₂Sc₃SbO₈', 'oxide', 212, 0.300, 0.588, 0.035, 3.74, 3, 2.10, 3.70],
  ['alex_agm005219489', 'Li₂(OH)Cl', 'oxyhalide', 62, 0.373, 0.447, 0.000, 5.09, 2, 1.50, 4.25],
  ['alex_agm003248240', 'Li₃ScCl₆', 'halide', 5, 0.394, 0.286, 0.015, 4.00, 2, 0.05, 4.25],
  ['alex_agm003486568', 'Li₂HfCl₆', 'halide', 58, 0.441, 0.310, 0.000, 3.92, 2, 0.05, 4.25],
  ['alex_agm003696292', 'Li₆MgCl₈', 'halide', 225, 0.448, 0.266, 0.016, 6.00, 2, 0.00, 4.25],
];
for (const [id, formula, cls, sg, ea3d, rb3d, hull, eg, tier, vRed, vOx] of flagshipSpecs) {
  const c = candById.get(id);
  assert.ok(c, `Flagship candidate ${id} must exist`);
  assert.equal(c.formula, formula, `${id} display formula`);
  assert.equal(c.chemClass, cls, `${id} class`);
  assert.equal(c.sgNum, sg, `${id} SG`);
  approxEq(c.ea3d, ea3d, 0.001, `${id} ea3d`);
  approxEq(c.rb3d, rb3d, 0.001, `${id} rb3d`);
  approxEq(c.eHullEv, hull, 0.001, `${id} hull`);
  approxEq(c.bandGapEv, eg, 0.01, `${id} eg`);
  assert.equal(c.airTier, tier, `${id} airTier`);
  approxEq(c.vRed, vRed, 0.01, `${id} vRed`);
  approxEq(c.vOx, vOx, 0.01, `${id} vOx`);
}
// Verify exact Li2Ta2O3F6 lattice constants & BVSE winding summary
const liTa = candById.get('alex_agm003246039');
approxEq(liTa.cell.a, 5.6766, 0.001, 'Li2Ta2O3F6 cell.a');
approxEq(liTa.cell.c, 21.3063, 0.001, 'Li2Ta2O3F6 cell.c');
approxEq(liTa.cell.gamma, 120.0, 0.05, 'Li2Ta2O3F6 cell.gamma');
approxEq(liTa.rCav, 1.453, 0.001, 'Li2Ta2O3F6 rCav');
approxEq(liTa.vAcc05 * 100, 21.1, 0.1, 'Li2Ta2O3F6 V_acc(0.5eV)');
approxEq(liTa.liLiMin, 3.06, 0.01, 'Li2Ta2O3F6 d_Li-Li');
console.log('✓ Verified all 7 flagship candidate metrics & Li₂Ta₂O₃F₆ crystallographic parameters verbatim');

// 5. Verify OOD Cliff benchmark numbers verbatim against CSVs in results/
const protoUnc = parseCsv(fs.readFileSync(path.join(SRC_RESULTS, 'benchmark_prototype_ood_uncensored.csv'), 'utf8'));
const pMap = Object.fromEntries(protoUnc.map((r) => [r.model, r]));

assert.equal(benchmarks.nEvalProtoUnc, 285, 'Prototype OOD n_eval must be 285');
assert.equal(benchmarks.bootstrapP, 0.0002, 'Bootstrap p must be 0.0002');
approxEq(benchmarks.chemsysTwoSidedP, 0.0304, 1e-4, 'Chemsys two-sided p must be 0.0304');
approxEq(benchmarks.chemsysGroupedP, 0.0744, 1e-4, 'Chemsys grouped sensitivity p must be 0.0744');
approxEq(benchmarks.foldTrainMeanR2, -0.1239, 1e-3, 'Fold training mean R2 must be -0.124');
assert.equal(benchmarks.oodCliffModels.length, 7, 'OOD Cliff chart must display all 7 models');

for (const m of benchmarks.oodCliffModels) {
  const src = pMap[m.key];
  assert.ok(src, `OOD model ${m.key} must exist in benchmark_prototype_ood_uncensored.csv`);
  approxEq(m.r2, Number(src.r2), 1e-4, `${m.key} r2`);
  approxEq(m.mae, Number(src.mae), 1e-4, `${m.key} mae`);
  approxEq(m.spearman, Number(src.spearman), 1e-4, `${m.key} spearman`);
  approxEq(m.auroc, Number(src.auroc_1e4), 1e-4, `${m.key} auroc`);
}
approxEq(benchmarks.oodCliffModels[0].r2, 0.243, 0.001, 'Rust 3D Transport Physics R2');
approxEq(benchmarks.oodCliffModels[0].auroc, 0.7035, 0.0005, 'Rust 3D Transport Physics AUROC must be 0.7035');
approxEq(benchmarks.oodCliffModels[1].r2, 0.221, 0.001, 'PhysMLIP Fusion R2 must be 0.221');
approxEq(benchmarks.oodCliffModels[2].r2, 0.154, 0.001, 'Unfitted Physics Phi_0 R2');
approxEq(benchmarks.oodCliffModels[3].r2, -0.026, 0.001, 'CHGNet R2');
approxEq(benchmarks.oodCliffModels[4].r2, -0.150, 0.001, 'MACE-MP-0 R2');
approxEq(benchmarks.oodCliffModels[5].r2, -0.415, 0.001, 'CGCNN-3D R2');
approxEq(benchmarks.oodCliffModels[6].r2, -0.539, 0.001, 'Magpie RF R2');

// Verify companion cards strictly match repaired benchmarks (no mismatched AUROC, no leaked one-sided p)
const cardById = Object.fromEntries(benchmarks.companionCards.map((c) => [c.id, c]));
assert.equal(benchmarks.nChemsysUnc, 135, 'Uncensored n=285 must report 135 unique chemical-system groups');
assert.equal(benchmarks.nEvalEaClean, 167, 'Conflict-free Ea cohort must report n = 167');
assert.ok(cardById['proto-ood'].primaryStat.includes('AUROC 0.7035'), 'proto-ood card must report Physics-Only AUROC 0.7035');
assert.ok(cardById['proto-ood'].comparison.includes('StructureMatcher'), 'proto-ood card must cite StructureMatcher sensitivity');
assert.ok(!cardById['proto-ood'].primaryStat.includes('0.710'), 'proto-ood card must NOT leak ZeroShot AUROC 0.710');
assert.ok(cardById['chemsys-ood'].cohort.includes('135 groups'), 'chemsys-ood card must report 135 chemical-system groups');
assert.ok(cardById['chemsys-ood'].comparison.includes('two-sided p = 0.030'), 'chemsys-ood card must report two-sided p = 0.030');
assert.ok(cardById['chemsys-ood'].comparison.includes('grouped p = 0.074'), 'chemsys-ood card must report grouped p = 0.074');
assert.ok(!cardById['chemsys-ood'].comparison.includes('0.015'), 'chemsys-ood card must NOT leak one-sided p = 0.015');
assert.equal(cardById['ea-ood'].cohort, 'n = 167 conflict-free', 'ea-ood card must report conflict-free n = 167 cohort');
assert.ok(cardById['ea-ood'].primaryStat.includes('0.179 eV MAE'), 'ea-ood card must report conflict-free PhysMLIP 0.179 eV MAE');
assert.ok(cardById['ea-ood'].primaryStat.includes('+0.728'), 'ea-ood card must report conflict-free PhysMLIP rho = +0.728');
assert.ok(cardById['ea-ood'].primaryStat.includes('+0.328'), 'ea-ood card must report conflict-free PhysMLIP R2 = +0.328');
assert.equal(benchmarks.structureMatcherSensitivity.nGroups, 14, 'StructureMatcher sensitivity must report 14 merged groups');
approxEq(benchmarks.structureMatcherSensitivity.physicsR2, 0.2027, 1e-3, 'StructureMatcher Physics-Only R2');
approxEq(benchmarks.structureMatcherSensitivity.fusionR2, 0.1950, 1e-3, 'StructureMatcher PhysMLIP Fusion R2');
console.log('✓ Verified all 7 OOD Cliff models, StructureMatcher sensitivity & companion cards verbatim against results/*.csv');

// 6. Static Hygiene Audit: Zero PII, zero local home paths, zero placeholder affiliation, zero timing fluff, border-radius <= 4px
const srcFiles = [];
function collectFiles(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (['node_modules', 'dist', 'cifs'].includes(entry.name)) continue;
      collectFiles(full);
    } else if (/\.(ts|tsx|css|html|json)$/.test(entry.name)) {
      srcFiles.push(full);
    }
  }
}
collectFiles(path.join(WEB_DIR, 'src'));
srcFiles.push(path.join(WEB_DIR, 'index.html'));

const forbidden = [
  { re: new RegExp(['', 'Users', ''].join('/')), label: 'local home path' },
  { re: new RegExp(['Independent', 'Researcher'].join(' '), 'i'), label: 'placeholder affiliation' },
  { re: /@[a-z0-9.-]+\.(com|edu|org|io)/i, label: 'personal email' },
  { re: /\b\d+(?:\.\d+)?\s*ms\b/i, label: 'timing fluff (*ms*)' },
  { re: /\bair[- ]stable\b/i, label: 'blanket air-stable claim' },
  { re: /\bbrand[- ]new crystal shapes\b/i, label: 'overbroad Brand-New Crystal Shapes label' },
  { re: /305[^.\n]{0,100}from Alexandria PBE (?:and|&) Materials Project/i, label: 'inaccurate 305-candidate Materials Project source attribution' },
  { re: /\bfrom Alexandria PBE (?:and|&) Materials Project\b/i, label: 'inaccurate retained-candidate Materials Project attribution' },
  { re: /\bEach crystal is stable\b/i, label: 'computational cutoff overclaim (Each crystal is stable)' },
  { re: /\bEach blocks electrons\b/i, label: 'computational cutoff overclaim (Each blocks electrons)' },
  { re: /\b(?:is|are) stable\b/i, label: 'blanket stability claim (is/are stable)' },
  { re: /\bblocks electrons\b/i, label: 'blanket electron-blocking claim (blocks electrons)' },
  { re: /\bstable enough\b/i, label: 'blanket synthesis-stability claim (stable enough)' },
  { re: /\bstops battery shorts\b/i, label: 'blanket band-gap claim (stops battery shorts)' },
  { re: /\bElectron blocker\b/i, label: 'blanket band-gap verdict (Electron blocker)' },
  { re: /\bNear stable\b/i, label: 'imprecise E_hull label (Near stable -> DFT metastable)' },
  { re: new RegExp(['24733', '472'].join('')), label: 'pinned v1 Zenodo DOI (must use Concept DOI 24733471)' },
];
for (const file of srcFiles) {
  const content = fs.readFileSync(file, 'utf8');
  for (const { re, label } of forbidden) {
    assert.ok(!re.test(content), `Forbidden ${label} found in ${path.relative(WEB_DIR, file)}`);
  }
}
const workbenchSrc = fs.readFileSync(path.join(WEB_DIR, 'src/components/ElectrolyteWorkbench.tsx'), 'utf8');
assert.ok(
  workbenchSrc.includes('Each passes DFT screening cutoffs: calculated hull energy E_hull ≤ 0.05 eV/atom (51 on the hull, 254 metastable) and calculated band gap ≥ 2.0 eV (model screens, not lab proof of stability or electron blocking).'),
  'ElectrolyteWorkbench.tsx must state the exact DFT screening cutoffs and 51/254 hull split'
);
const readmePath = path.join(SRC_ROOT, 'README.md');
if (fs.existsSync(readmePath)) {
  const readmeText = fs.readFileSync(readmePath, 'utf8');
  assert.ok(!/\bStable enough to synthesize\b/i.test(readmeText), 'README.md must not claim "Stable enough to synthesize"');
  assert.ok(!/\bBlocks electrons\b/i.test(readmeText), 'README.md must not claim "Blocks electrons"');
  assert.ok(readmeText.includes('`51` on the hull, `254` metastable'), 'README.md must report exact 51 on hull / 254 metastable split');
}
const footerSrc = fs.readFileSync(path.join(WEB_DIR, 'src/components/ReferenceDrawersAndFooter.tsx'), 'utf8');
assert.ok(
  footerSrc.includes('https://doi.org/10.5281/zenodo.24733471'),
  'ReferenceDrawersAndFooter.tsx must point PAPER_URL to Concept DOI https://doi.org/10.5281/zenodo.24733471'
);

const css = fs.readFileSync(path.join(WEB_DIR, 'src/styles.css'), 'utf8');
const radii = [...css.matchAll(/border-radius:\s*([^;]+);/g)].map((m) => m[1].trim());
for (const r of radii) {
  if (r.startsWith('var(')) continue;
  const px = parseFloat(r);
  assert.ok(!r.includes('%') && Number.isFinite(px) && px <= 4, `CSS border-radius exceeds 4px: ${r}`);
}
const indexHtml = fs.readFileSync(path.join(WEB_DIR, 'index.html'), 'utf8');
const ldMatch = indexHtml.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/);
assert.ok(ldMatch, 'index.html must contain an application/ld+json block');
const ldJson = JSON.parse(ldMatch[1]);
const ldGraph = Array.isArray(ldJson['@graph']) ? ldJson['@graph'] : [ldJson];
const scholarlyNode = ldGraph.find((n) => n['@type'] === 'ScholarlyArticle' || (Array.isArray(n['@type']) && n['@type'].includes('ScholarlyArticle')));
const appNode = ldGraph.find((n) => n['@type'] === 'WebApplication' || (Array.isArray(n['@type']) && n['@type'].includes('WebApplication')));
assert.ok(scholarlyNode, 'index.html JSON-LD must include a ScholarlyArticle node');
assert.equal(
  scholarlyNode.license,
  'https://creativecommons.org/licenses/by/4.0/',
  'ScholarlyArticle.license must be CC BY 4.0 (matching live Zenodo record)'
);
assert.ok(appNode, 'index.html JSON-LD must include a WebApplication node');
assert.equal(
  appNode.license,
  'https://opensource.org/licenses/MIT',
  'WebApplication.license must remain MIT'
);

console.log(`✓ Static hygiene & JSON-LD audit passed across ${srcFiles.length} source files (ScholarlyArticle CC BY 4.0 / WebApplication MIT, 0 PII, 0 timing fluff, max radius <= 4px)`);
console.log('=== ALL DATA FIDELITY & HYGIENE CHECKS PASSED ===');
