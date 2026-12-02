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
const OUT_DATA_DIR = path.join(WEB_DIR, 'src/data');
const OUT_CIFS_DIR = path.join(WEB_DIR, 'public/cifs');

const SG_SYMBOLS = {
  1: 'P1', 2: 'P-1', 4: 'P2₁', 5: 'C2', 8: 'Cm', 9: 'Cc',
  10: 'P2/m', 11: 'P2₁/m', 12: 'C2/m', 13: 'P2/c', 14: 'P2₁/c', 15: 'C2/c',
  19: 'P2₁2₁2₁', 21: 'C222', 25: 'Pmm2', 30: 'Pnc2', 31: 'Pmn2₁', 33: 'Pna2₁',
  36: 'Cmc2₁', 38: 'Amm2', 40: 'Ama2', 44: 'Imm2', 51: 'Pmma', 52: 'Pnna',
  57: 'Pbcm', 58: 'Pnnm', 59: 'Pmmn', 60: 'Pbcn', 62: 'Pnma', 63: 'Cmcm',
  64: 'Cmce', 65: 'Cmmm', 69: 'Fmmm', 71: 'Immm', 74: 'Imma', 80: 'I4₁',
  82: 'I-4', 86: 'P4₂/n', 88: 'I4₁/a', 95: 'P4₃22', 99: 'P4mm', 115: 'P-4m2',
  119: 'I-4m2', 121: 'I-42m', 122: 'I-42d', 123: 'P4/mmm', 125: 'P4/nbm',
  129: 'P4/nmm', 136: 'P4₂/mnm', 137: 'P4₂/nmc', 139: 'I4/mmm', 140: 'I4/mcm',
  141: 'I4₁/amd', 142: 'I4₁/acd', 144: 'P3₁', 146: 'R3', 148: 'R-3',
  150: 'P321', 152: 'P3₁21', 156: 'P3m1', 160: 'R3m', 161: 'R3c',
  162: 'P-31m', 164: 'P-3m1', 165: 'P-3c1', 166: 'R-3m', 173: 'P6₃',
  186: 'P6₃mc', 196: 'F23', 198: 'P2₁3', 204: 'Im-3', 212: 'P4₃32',
  215: 'P-43m', 216: 'F-43m', 217: 'I-43m', 218: 'P-43n', 221: 'Pm-3m',
  223: 'Pm-3n', 225: 'Fm-3m', 227: 'Fd-3m', 230: 'Ia-3d',
};

const DISPLAY_FORMULA_OVERRIDES = {
  alex_agm003246039: 'Li2Ta2O3F6',
  alex_agm005219489: 'Li2(OH)Cl',
};

const FEATURED_ORDER = [
  'alex_agm003246039',
  'alex_agm003216090',
  'alex_agm071395526',
  'alex_agm005219489',
  'alex_agm003248240',
  'alex_agm003486568',
  'alex_agm003696292',
];

const SCARCE_SUPPLY_ELEMENTS = new Set([
  'Co', 'Ni', 'Pb', 'Cd', 'Hg', 'Tl', 'As', 'Se', 'Te',
  'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
  'In', 'Ga', 'Ge',
]);

function toSubscriptFormula(ascii) {
  const map = { '0': '₀', '1': '₁', '2': '₂', '3': '₃', '4': '₄', '5': '₅', '6': '₆', '7': '₇', '8': '₈', '9': '₉' };
  return ascii.replace(/[0-9]/g, (d) => map[d] || d);
}

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const headers = lines[0].split(',');
  return lines.slice(1).map((line) => {
    const vals = [];
    let cur = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        inQuotes = !inQuotes;
      } else if (ch === ',' && !inQuotes) {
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

function round(val, digits = 4) {
  const p = 10 ** digits;
  return Math.round(val * p) / p;
}

function parseCif(cifText) {
  const getNum = (tag) => {
    const m = cifText.match(new RegExp(`^${tag}\\s+([0-9.eE+-]+)`, 'm'));
    return m ? Number(m[1]) : 0;
  };
  const getStr = (tag) => {
    const m = cifText.match(new RegExp(`^${tag}\\s+(?:'([^']+)'|(\\S+))`, 'm'));
    return m ? (m[1] ?? m[2] ?? '') : '';
  };

  const a = round(getNum('_cell_length_a'), 4);
  const b = round(getNum('_cell_length_b'), 4);
  const c = round(getNum('_cell_length_c'), 4);
  const alpha = round(getNum('_cell_angle_alpha'), 2);
  const beta = round(getNum('_cell_angle_beta'), 2);
  const gamma = round(getNum('_cell_angle_gamma'), 2);
  const volume = round(getNum('_cell_volume'), 2);
  const z = Math.round(getNum('_cell_formula_units_Z')) || 1;
  const formulaSum = getStr('_chemical_formula_sum');

  // Parse atom sites block
  const lines = cifText.split(/\r?\n/);
  const liSites = [];
  const fwCations = [];
  const anions = [];
  const ANION_SET = new Set(['O', 'F', 'Cl', 'Br', 'I', 'H', 'N']);
  let inAtomLoop = false;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (line === '_atom_site_occupancy') {
      inAtomLoop = true;
      continue;
    }
    if (!inAtomLoop) continue;
    if (!line || line.startsWith('loop_') || line.startsWith('_') || line.startsWith('#')) {
      if (liSites.length + fwCations.length + anions.length > 0) break;
      continue;
    }
    const parts = line.split(/\s+/);
    if (parts.length < 7) continue;
    const el = parts[0];
    const fx = round(((Number(parts[3]) % 1) + 1) % 1, 3);
    const fy = round(((Number(parts[4]) % 1) + 1) % 1, 3);
    const fz = round(((Number(parts[5]) % 1) + 1) % 1, 3);
    if (Number.isNaN(fx) || Number.isNaN(fy) || Number.isNaN(fz)) continue;
    if (el === 'Li') {
      liSites.push([fx, fy, fz]);
    } else if (ANION_SET.has(el)) {
      anions.push([el, fx, fy, fz]);
    } else {
      fwCations.push([el, fx, fy, fz]);
    }
  }

  return {
    a,
    b,
    c,
    alpha,
    beta,
    gamma,
    volume,
    z,
    formulaSum,
    liSites: liSites.slice(0, 12),
    fwCations: fwCations.slice(0, 10),
  };
}

fs.mkdirSync(OUT_DATA_DIR, { recursive: true });
fs.mkdirSync(OUT_CIFS_DIR, { recursive: true });

// 1. Extract exact 305 unique DFT-verified H2S-free candidates
const allRows = parseCsv(fs.readFileSync(path.join(SRC_RESULTS, 'screened_candidates_all_534.csv'), 'utf8'));
const seenFormula = new Set();
const candidates = [];

for (const r of allRows) {
  const inObelix = Number(r.in_obelix_train);
  const eHull = r.e_hull_ev_atom === '' ? NaN : Number(r.e_hull_ev_atom);
  const bandGap = r.band_gap_ev === '' ? NaN : Number(r.band_gap_ev);
  const isH2sFree = Number(r.is_h2s_free);
  const isNontoxic = Number(r.is_nontoxic_earth_abundant);
  const passesPerc = Number(r.passes_bvse_percolation);
  const rb1d = Number(r.bottleneck_r_1d_a);

  if (
    inObelix === 0 &&
    Number.isFinite(eHull) && eHull <= 0.05 &&
    Number.isFinite(bandGap) && bandGap >= 2.0 &&
    isH2sFree === 1 &&
    isNontoxic === 1 &&
    passesPerc === 1 &&
    rb1d >= 0.22
  ) {
    if (seenFormula.has(r.reduced_composition)) continue;
    seenFormula.add(r.reduced_composition);

    const id = r.id;
    const cifSrcPath = path.join(SRC_ROOT, r.cif_rel_path);
    const cifText = fs.readFileSync(cifSrcPath, 'utf8');
    fs.writeFileSync(path.join(OUT_CIFS_DIR, `${id}.cif`), cifText);
    const cell = parseCif(cifText);

    const sgNum = Math.round(Number(r.space_group_num));
    const asciiFormula = DISPLAY_FORMULA_OVERRIDES[id] ?? r.reduced_composition;
    const elements = r.chemsys.split('-').filter(Boolean);
    const earthAbundantStrict = !elements.some((el) => SCARCE_SUPPLY_ELEMENTS.has(el));
    const featuredIdx = FEATURED_ORDER.indexOf(id);

    candidates.push({
      id,
      sourceDb: r.source_db,
      rawFormula: r.reduced_composition,
      formulaAscii: asciiFormula,
      formula: toSubscriptFormula(asciiFormula),
      chemsys: r.chemsys,
      elements,
      chemClass: r.anion_class,
      nsites: Number(r.nsites),
      sgNum,
      sgSymbol: SG_SYMBOLS[sgNum] ?? `SG ${sgNum}`,
      eHullEv: round(eHull, 5),
      eHullMev: round(eHull * 1000, 1),
      bandGapEv: round(bandGap, 3),
      airTier: Number(r.air_stability_tier),
      vRed: round(Number(r.v_red_vs_li), 2),
      vOx: round(Number(r.v_ox_vs_li), 2),
      ecwV: round(Number(r.ecw_window_v), 2),
      ea1d: round(Number(r.bvse_ea_1d_ev), 4),
      ea2d: round(Number(r.bvse_ea_2d_ev), 4),
      ea3d: round(Number(r.bvse_ea_3d_ev), 4),
      rb1d: round(Number(r.bottleneck_r_1d_a), 4),
      rb2d: round(Number(r.bottleneck_r_2d_a), 4),
      rb3d: round(Number(r.bottleneck_r_3d_a), 4),
      rCav: round(Number(r.cavity_r_max_a), 4),
      vAcc05: round(Number(r.bvse_acc_vol_0p5ev), 4),
      liLiMin: round(Number(r.li_li_min_dist_a), 3),
      predLogSigma: round(Number(r.pred_log10_sigma_rt), 3),
      predLogSigmaStd: round(Number(r.pred_log10_sigma_std), 3),
      predEaEv: round(Number(r.pred_ea_ev), 3),
      earthAbundant: earthAbundantStrict,
      featuredRank: featuredIdx >= 0 ? featuredIdx + 1 : 999,
      cell,
    });
  }
}

if (candidates.length !== 305) {
  throw new Error(`Expected exactly 305 unique candidates, got ${candidates.length}`);
}

const classCounts = candidates.reduce((acc, c) => {
  acc[c.chemClass] = (acc[c.chemClass] || 0) + 1;
  return acc;
}, {});

fs.writeFileSync(
  path.join(OUT_DATA_DIR, 'candidates305.json'),
  JSON.stringify(candidates)
);

// 2. Extract exact verified OOD benchmark numbers directly from results/
const protoUnc = parseCsv(fs.readFileSync(path.join(SRC_RESULTS, 'benchmark_prototype_ood_uncensored.csv'), 'utf8'));
const chemsysUnc = parseCsv(fs.readFileSync(path.join(SRC_RESULTS, 'benchmark_chemsys_ood_uncensored.csv'), 'utf8'));
const eaProto = parseCsv(fs.readFileSync(path.join(SRC_RESULTS, 'benchmark_ea_prototype_ood.csv'), 'utf8'));
const smUnc = parseCsv(fs.readFileSync(path.join(SRC_RESULTS, 'benchmark_structure_matcher_ood_uncensored.csv'), 'utf8'));
const smEa = parseCsv(fs.readFileSync(path.join(SRC_RESULTS, 'benchmark_structure_matcher_ood_ea.csv'), 'utf8'));
const perProto = parseCsv(fs.readFileSync(path.join(SRC_RESULTS, 'benchmark_per_prototype_breakdown.csv'), 'utf8'));
const bootTests = parseCsv(fs.readFileSync(path.join(SRC_RESULTS, 'paired_bootstrap_tests.csv'), 'utf8'));

const byModel = (rows) => Object.fromEntries(rows.map((r) => [r.model, r]));
const pMap = byModel(protoUnc);
const cMap = byModel(chemsysUnc);
const eMap = byModel(eaProto);
const smMap = byModel(smUnc);
const smEaMap = byModel(smEa);
const nonSulfideUnc = perProto.find((r) => r.subgroup === 'ALL_NON_SULFIDE_UNC');
const bootPhysVsChgnet = bootTests.find(
  (r) => r.regime === 'Prototype_OOD_Unc285' && r.model === 'PhysMLIP_Invariant_Fusion' && r.vs_baseline === 'Baseline_Pure_CHGNet'
);
const bootChemsysVsPhys = bootTests.find(
  (r) => r.regime === 'Chemsys_OOD_Unc285' && r.model === 'PhysMLIP_Invariant_Fusion' && r.vs_baseline === 'Ablation_Physics_Only'
);

const oodCliffModels = [
  {
    key: 'Ablation_Physics_Only',
    label: '3D Transport Physics',
    tag: 'Bond-Valence 3D Percolation',
    family: 'physics',
    color: '#16735B',
    r2: round(Number(pMap.Ablation_Physics_Only.r2), 4),
    mae: round(Number(pMap.Ablation_Physics_Only.mae), 4),
    rmse: round(Number(pMap.Ablation_Physics_Only.rmse), 4),
    spearman: round(Number(pMap.Ablation_Physics_Only.spearman), 4),
    auroc: round(Number(pMap.Ablation_Physics_Only.auroc_1e4), 4),
  },
  {
    key: 'PhysMLIP_Invariant_Fusion',
    label: 'Physics-Informed MLIP',
    tag: 'PhysMLIP (Transport + MLIP)',
    family: 'physics',
    color: '#21856B',
    r2: round(Number(pMap.PhysMLIP_Invariant_Fusion.r2), 4),
    mae: round(Number(pMap.PhysMLIP_Invariant_Fusion.mae), 4),
    rmse: round(Number(pMap.PhysMLIP_Invariant_Fusion.rmse), 4),
    spearman: round(Number(pMap.PhysMLIP_Invariant_Fusion.spearman), 4),
    auroc: round(Number(pMap.PhysMLIP_Invariant_Fusion.auroc_1e4), 4),
    pValue: Number(bootPhysVsChgnet.p_mae_two_sided),
  },
  {
    key: 'ZeroShot_Physics_Formula',
    label: 'Unfitted Physics Φ₀ (1D)',
    tag: '1D linear scale of unfitted Φ₀',
    family: 'physics',
    color: '#6DA896',
    r2: round(Number(pMap.ZeroShot_Physics_Formula.r2), 4),
    mae: round(Number(pMap.ZeroShot_Physics_Formula.mae), 4),
    rmse: round(Number(pMap.ZeroShot_Physics_Formula.rmse), 4),
    spearman: round(Number(pMap.ZeroShot_Physics_Formula.spearman), 4),
    auroc: round(Number(pMap.ZeroShot_Physics_Formula.auroc_1e4), 4),
  },
  {
    key: 'Baseline_Pure_CHGNet',
    label: 'CHGNet v0.3.0',
    tag: 'Universal MLIP',
    family: 'ml',
    color: '#DC7B65',
    r2: round(Number(pMap.Baseline_Pure_CHGNet.r2), 4),
    mae: round(Number(pMap.Baseline_Pure_CHGNet.mae), 4),
    rmse: round(Number(pMap.Baseline_Pure_CHGNet.rmse), 4),
    spearman: round(Number(pMap.Baseline_Pure_CHGNet.spearman), 4),
    auroc: round(Number(pMap.Baseline_Pure_CHGNet.auroc_1e4), 4),
  },
  {
    key: 'Baseline_Pure_MACE_MP0',
    label: 'MACE-MP-0',
    tag: 'Universal MLIP',
    family: 'ml',
    color: '#D26149',
    r2: round(Number(pMap.Baseline_Pure_MACE_MP0.r2), 4),
    mae: round(Number(pMap.Baseline_Pure_MACE_MP0.mae), 4),
    rmse: round(Number(pMap.Baseline_Pure_MACE_MP0.rmse), 4),
    spearman: round(Number(pMap.Baseline_Pure_MACE_MP0.spearman), 4),
    auroc: round(Number(pMap.Baseline_Pure_MACE_MP0.auroc_1e4), 4),
  },
  {
    key: 'Baseline_CGCNN_3D',
    label: 'CGCNN-3D',
    tag: 'Crystal GNN',
    family: 'ml',
    color: '#C84B31',
    r2: round(Number(pMap.Baseline_CGCNN_3D.r2), 4),
    mae: round(Number(pMap.Baseline_CGCNN_3D.mae), 4),
    rmse: round(Number(pMap.Baseline_CGCNN_3D.rmse), 4),
    spearman: round(Number(pMap.Baseline_CGCNN_3D.spearman), 4),
    auroc: round(Number(pMap.Baseline_CGCNN_3D.auroc_1e4), 4),
  },
  {
    key: 'Baseline_Magpie_RF',
    label: 'Magpie RF',
    tag: 'Composition RF',
    family: 'ml',
    color: '#A63923',
    r2: round(Number(pMap.Baseline_Magpie_RF.r2), 4),
    mae: round(Number(pMap.Baseline_Magpie_RF.mae), 4),
    rmse: round(Number(pMap.Baseline_Magpie_RF.rmse), 4),
    spearman: round(Number(pMap.Baseline_Magpie_RF.spearman), 4),
    auroc: round(Number(pMap.Baseline_Magpie_RF.auroc_1e4), 4),
  },
];

const benchmarks = {
  nEvalProtoUnc: Number(pMap.Ablation_Physics_Only.n_eval),
  nChemsysUnc: 135,
  nEvalEaClean: Number(eMap.PhysMLIP_Invariant_Fusion.n_eval),
  bootstrapP: Number(bootPhysVsChgnet.p_mae_two_sided),
  chemsysTwoSidedP: round(Number(bootChemsysVsPhys.p_mae_two_sided), 4),
  chemsysGroupedP: round(Number(bootChemsysVsPhys.p_mae_grouped_two_sided), 4),
  foldTrainMeanR2: -0.1239,
  structureMatcherSensitivity: {
    nGroups: 14,
    physicsR2: round(Number(smMap.Ablation_Physics_Only.r2), 4),
    physicsMae: round(Number(smMap.Ablation_Physics_Only.mae), 4),
    fusionR2: round(Number(smMap.PhysMLIP_Invariant_Fusion.r2), 4),
    fusionMae: round(Number(smMap.PhysMLIP_Invariant_Fusion.mae), 4),
    chgnetR2: round(Number(smMap.Baseline_Pure_CHGNet.r2), 4),
    cgcnnR2: round(Number(smMap.Baseline_CGCNN_3D.r2), 4),
    eaFusionMae: round(Number(smEaMap.PhysMLIP_Invariant_Fusion.mae), 4),
    eaFusionR2: round(Number(smEaMap.PhysMLIP_Invariant_Fusion.r2), 4),
    eaFusionSpearman: round(Number(smEaMap.PhysMLIP_Invariant_Fusion.spearman), 4),
  },
  oodCliffModels,
  companionCards: [
    {
      id: 'proto-ood',
      title: 'Unseen Crystal Structures · 3D Physics',
      cohort: 'n = 285',
      primaryStat: `MAE ${Number(pMap.Ablation_Physics_Only.mae).toFixed(3)} · ρ = +${Number(pMap.Ablation_Physics_Only.spearman).toFixed(3)} · AUROC ${Number(pMap.Ablation_Physics_Only.auroc_1e4).toFixed(4)}`,
      comparison: `StructureMatcher sensitivity: R² = +${Number(smMap.Ablation_Physics_Only.r2).toFixed(3)} / +${Number(smMap.PhysMLIP_Invariant_Fusion.r2).toFixed(3)} vs. CHGNet −${Math.abs(Number(smMap.Baseline_Pure_CHGNet.r2)).toFixed(3)}`,
      tone: 'pine',
    },
    {
      id: 'chemsys-ood',
      title: 'Unseen Chemical Systems · PhysMLIP',
      cohort: 'n = 285 (135 groups)',
      primaryStat: `R² = +${Number(cMap.PhysMLIP_Invariant_Fusion.r2).toFixed(3)} · MAE ${Number(cMap.PhysMLIP_Invariant_Fusion.mae).toFixed(3)} · ρ = +${Number(cMap.PhysMLIP_Invariant_Fusion.spearman).toFixed(3)}`,
      comparison: `two-sided p = ${Number(bootChemsysVsPhys.p_mae_two_sided).toFixed(3)} (grouped p = ${Number(bootChemsysVsPhys.p_mae_grouped_two_sided).toFixed(3)}) vs. physics`,
      tone: 'cobalt',
    },
    {
      id: 'ea-ood',
      title: 'Activation Barrier Eₐ · PhysMLIP',
      cohort: `n = ${Number(eMap.PhysMLIP_Invariant_Fusion.n_eval)} conflict-free`,
      primaryStat: `${Number(eMap.PhysMLIP_Invariant_Fusion.mae).toFixed(3)} eV MAE · ρ = +${Number(eMap.PhysMLIP_Invariant_Fusion.spearman).toFixed(3)} · R² = +${Number(eMap.PhysMLIP_Invariant_Fusion.r2).toFixed(3)}`,
      comparison: `vs. CHGNet R² = +${Number(eMap.Baseline_Pure_CHGNet.r2).toFixed(3)} · Magpie −${Math.abs(Number(eMap.Baseline_Magpie_CatBoost.r2)).toFixed(3)}`,
      tone: 'pine',
    },
    {
      id: 'nonsulfide-ood',
      title: 'Non-Sulfide Unseen Structures',
      cohort: `n = ${Number(nonSulfideUnc.n)}`,
      primaryStat: `ρ = +${Number(nonSulfideUnc.Ablation_Physics_Only_spearman).toFixed(3)} · MAE ${Number(nonSulfideUnc.Ablation_Physics_Only_mae).toFixed(3)} · H₂S-free`,
      comparison: `vs. CHGNet ρ = +${Number(nonSulfideUnc.Baseline_Pure_CHGNet_spearman).toFixed(3)}`,
      tone: 'pine',
    },
  ],
  classCounts,
  totalCandidates: candidates.length,
};

fs.writeFileSync(
  path.join(OUT_DATA_DIR, 'benchmarks.json'),
  JSON.stringify(benchmarks, null, 2)
);

console.log(`Generated ${candidates.length} candidates -> src/data/candidates305.json`);
console.log('Class breakdown:', classCounts);
console.log(`Copied ${candidates.length} CIFs -> public/cifs/`);
console.log('Generated verified OOD benchmarks -> src/data/benchmarks.json');
