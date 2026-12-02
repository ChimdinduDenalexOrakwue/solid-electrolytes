export type ChemClass = 'halide' | 'oxide' | 'oxyhalide' | 'borohydride';
export type ChemFilter = 'all' | 'oxide' | 'halide' | 'oxyhalide';
export type SortField =
  | 'featured'
  | 'formula'
  | 'chemClass'
  | 'ea3d'
  | 'rb3d'
  | 'eHullEv'
  | 'bandGapEv'
  | 'airTier';
export type SortDir = 'asc' | 'desc';

export interface CrystalCell {
  a: number;
  b: number;
  c: number;
  alpha: number;
  beta: number;
  gamma: number;
  volume: number;
  z: number;
  formulaSum: string;
  liSites: [number, number, number][];
  fwCations: [string, number, number, number][];
}

export interface Candidate {
  id: string;
  sourceDb: string;
  rawFormula: string;
  formulaAscii: string;
  formula: string;
  chemsys: string;
  elements: string[];
  chemClass: ChemClass;
  nsites: number;
  sgNum: number;
  sgSymbol: string;
  eHullEv: number;
  eHullMev: number;
  bandGapEv: number;
  airTier: 1 | 2 | 3;
  vRed: number;
  vOx: number;
  ecwV: number;
  ea1d: number;
  ea2d: number;
  ea3d: number;
  rb1d: number;
  rb2d: number;
  rb3d: number;
  rCav: number;
  vAcc05: number;
  liLiMin: number;
  predLogSigma: number;
  predLogSigmaStd: number;
  predEaEv: number;
  earthAbundant: boolean;
  featuredRank: number;
  cell: CrystalCell;
}

export interface OodModelMetric {
  key: string;
  label: string;
  tag: string;
  family: 'physics' | 'ml';
  color: string;
  r2: number;
  mae: number;
  rmse: number;
  spearman: number;
  auroc: number;
  pValue?: number;
}

export interface CompanionOodCard {
  id: string;
  title: string;
  cohort: string;
  primaryStat: string;
  comparison: string;
  tone: 'pine' | 'cobalt';
}

export interface StructureMatcherSensitivity {
  nGroups: number;
  physicsR2: number;
  physicsMae: number;
  fusionR2: number;
  fusionMae: number;
  chgnetR2: number;
  cgcnnR2: number;
  eaFusionMae: number;
  eaFusionR2: number;
  eaFusionSpearman: number;
}

export interface BenchmarkData {
  nEvalProtoUnc: number;
  nChemsysUnc: number;
  nEvalEaClean: number;
  bootstrapP: number;
  chemsysTwoSidedP: number;
  chemsysGroupedP: number;
  foldTrainMeanR2: number;
  structureMatcherSensitivity: StructureMatcherSensitivity;
  oodCliffModels: OodModelMetric[];
  companionCards: CompanionOodCard[];
  classCounts: Record<string, number>;
  totalCandidates: number;
}

export interface GlossaryItem {
  term: string;
  definition: string;
}

export const GLOSSARY_ITEMS: ReadonlyArray<GlossaryItem> = [
  {
    term: 'BVSE (Bond-Valence Pathway / Site Energy)',
    definition:
      'A first-principles 3D energy map showing how tightly a crystal lattice holds a lithium ion at every grid point. Low valleys are preferred Li⁺ sites; ridge heights between valleys set the migration barrier.',
  },
  {
    term: '3D Percolation Barrier (Eₐ)',
    definition:
      'The lowest energy hill a Li⁺ ion must climb to travel continuously across all three periodic crystal lattice axes, solved exactly using our 3D periodic path-percolation solver.',
  },
  {
    term: 'Bottleneck Radius (3D Channel Width)',
    definition:
      'The narrowest open hard-sphere channel radius along the continuous 3D lithium path, measured in Ångströms. Wider bottlenecks reduce steric crowding for moving Li⁺ ions.',
  },
  {
    term: 'Energy Above Hull (DFT Hull Energy)',
    definition:
      'Density Functional Theory (DFT, PBE functional) thermodynamic decomposition energy in eV/atom (or meV/atom). Values of 0.000 eV/atom mark ground-state crystals; ≤ 0.05 eV/atom indicates realistic synthesizability.',
  },
  {
    term: 'Electronic Band Gap (DFT)',
    definition:
      'Density Functional Theory (DFT, PBE) electronic gap in eV. Solid electrolytes need a gap ≥ 2.0 eV so electrons are blocked and only Li⁺ ions cross between anode and cathode.',
  },
  {
    term: 'Estimated Handling Tiers (Elemental Rules)',
    definition:
      'Elemental-rule moisture-handling screening estimates across H₂S-free chemistries (not measured physical stability): Est. ambient air (124 oxides, fluorides, oxyfluorides), Est. dry-room (95 hygroscopic chlorides and oxychlorides), and Est. inert (86 H₂S-free bromides, iodides, and borohydrides).',
  },
  {
    term: 'PhysMLIP (Physics-Informed MLIP)',
    definition:
      'Our fusion of 3D Bond-Valence ion-transport physics with disorder-invariant features from Machine-Learning Interatomic Potentials (CHGNet and MACE-MP-0).',
  },
  {
    term: 'Unseen Crystal & Chemical System Splits',
    definition:
      'Primary 8-fold cross-validation on OBELiX (whose public CIFs include symmetry-preserving coordinate perturbations and 61/321 close-match entries) groups structures using 18 heuristic canonical crystal-family labels while excluding any shared chemical system. An additional 8-fold pymatgen StructureMatcher anonymous structural-analogue holdout sensitivity (14 merged groups; catching Li₃N ↔ Li₃P at RMS 0.0100) confirms the same positive physics generalization (R² = +0.203 / +0.195 vs. all pure ML baselines −0.084 to −0.643).',
  },
  {
    term: 'Estimated Electrochemical Window (ECW)',
    definition:
      'Element-calibrated thermodynamic voltage-window approximation (vs. Li/Li⁺, not full compound-specific grand-potential DFT phase diagrams or measured physical stability) estimating resistance to anode reduction and high-voltage cathode oxidation (≥ 4.2 V).',
  },
];

export const QUICK_INSPECTOR_IDS: ReadonlyArray<string> = [
  'alex_agm003246039',
  'alex_agm003216090',
  'alex_agm003248240',
  'alex_agm005219489',
];

export const DEFAULT_CANDIDATE_ID = 'alex_agm003246039';

export function formatClassLabel(chemClass: ChemClass): string {
  switch (chemClass) {
    case 'oxide':
      return 'Oxide';
    case 'halide':
      return 'Halide';
    case 'oxyhalide':
      return 'Oxyhalide';
    case 'borohydride':
      return 'Borohydride';
  }
}

export function formatAirTierLabel(tier: 1 | 2 | 3): string {
  if (tier === 3) return 'Est. ambient air';
  if (tier === 2) return 'Est. dry-room';
  return 'Est. inert (H₂S-free)';
}

export function formatAirTierShort(tier: 1 | 2 | 3): string {
  if (tier === 3) return 'Est. ambient air';
  if (tier === 2) return 'Est. dry-room';
  return 'Est. inert (H₂S-free)';
}

export function formatBarrierVerdict(ea3d: number): { label: string; tone: 'pine' | 'cobalt' | 'terracotta' } {
  if (ea3d <= 0.38) return { label: 'Fast 3D tunnel', tone: 'pine' };
  if (ea3d <= 0.55) return { label: 'Open 3D path', tone: 'cobalt' };
  return { label: 'High barrier', tone: 'terracotta' };
}

export function formatGapVerdict(eg: number): { label: string; tone: 'cobalt' | 'pine' } {
  if (eg >= 3.5) return { label: 'Electron blocker', tone: 'cobalt' };
  return { label: 'Insulating', tone: 'pine' };
}

export function buildFilteredCsv(rows: ReadonlyArray<Candidate>): string {
  const headers = [
    'id',
    'formula',
    'raw_composition',
    'class',
    'space_group_num',
    'space_group_symbol',
    'bvse_ea_1d_ev',
    'bvse_ea_2d_ev',
    'bvse_ea_3d_ev',
    'bottleneck_r_3d_a',
    'e_hull_ev_atom',
    'band_gap_ev',
    'air_stability_tier',
    'v_red_vs_li',
    'v_ox_vs_li',
    'cavity_r_max_a',
    'bvse_acc_vol_0p5ev',
    'li_li_min_dist_a',
    'earth_abundant',
    'source_db',
  ];
  const esc = (v: string | number | boolean) => {
    const s = String(v);
    return s.includes(',') || s.includes('"') ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [headers.join(',')];
  for (const c of rows) {
    lines.push(
      [
        c.id,
        c.formulaAscii,
        c.rawFormula,
        c.chemClass,
        c.sgNum,
        c.sgSymbol,
        c.ea1d.toFixed(4),
        c.ea2d.toFixed(4),
        c.ea3d.toFixed(4),
        c.rb3d.toFixed(4),
        c.eHullEv.toFixed(5),
        c.bandGapEv.toFixed(3),
        c.airTier,
        c.vRed.toFixed(2),
        c.vOx.toFixed(2),
        c.rCav.toFixed(4),
        c.vAcc05.toFixed(4),
        c.liLiMin.toFixed(3),
        c.earthAbundant ? 1 : 0,
        c.sourceDb,
      ]
        .map(esc)
        .join(',')
    );
  }
  return lines.join('\n') + '\n';
}

export function buildCifPreviewText(c: Candidate): string {
  const { cell } = c;
  return [
    `data_${c.rawFormula}  # ${c.id} · SG ${c.sgNum} (${c.sgSymbol})`,
    `_cell_length_a    ${cell.a.toFixed(4)}   _cell_angle_alpha   ${cell.alpha.toFixed(2)}`,
    `_cell_length_b    ${cell.b.toFixed(4)}   _cell_angle_beta    ${cell.beta.toFixed(2)}`,
    `_cell_length_c    ${cell.c.toFixed(4)}   _cell_angle_gamma   ${cell.gamma.toFixed(2)}`,
    `_cell_volume      ${cell.volume.toFixed(2)}  _chemical_formula_sum  '${cell.formulaSum}'`,
    `# rust_bvse Z^3: Ea_3D=${c.ea3d.toFixed(3)} eV · r_b,3D=${c.rb3d.toFixed(3)} A · r_cav=${c.rCav.toFixed(3)} A · V_acc(0.5eV)=${(c.vAcc05 * 100).toFixed(1)}% · d_Li-Li=${c.liLiMin.toFixed(2)} A`,
  ].join('\n');
}

export function triggerDownload(filename: string, content: string, mime = 'text/plain;charset=utf-8'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export async function downloadCandidateCif(c: Candidate): Promise<void> {
  try {
    const res = await fetch(`/cifs/${c.id}.cif`);
    if (res.ok) {
      const text = await res.text();
      if (text.includes('_cell_length_a')) {
        triggerDownload(`${c.id}_${c.formulaAscii.replace(/[^A-Za-z0-9]/g, '')}.cif`, text, 'chemical/x-cif;charset=utf-8');
        return;
      }
    }
  } catch {
    // Fallback below if offline or static file unavailable
  }
  triggerDownload(
    `${c.id}_${c.formulaAscii.replace(/[^A-Za-z0-9]/g, '')}.cif`,
    buildCifPreviewText(c) + '\n',
    'chemical/x-cif;charset=utf-8'
  );
}

export function downloadCandidateJson(c: Candidate): void {
  const payload = {
    id: c.id,
    formula: c.formulaAscii,
    raw_composition: c.rawFormula,
    class: c.chemClass,
    source_db: c.sourceDb,
    space_group: { number: c.sgNum, symbol: c.sgSymbol },
    lattice: {
      a_angstrom: c.cell.a,
      b_angstrom: c.cell.b,
      c_angstrom: c.cell.c,
      alpha_deg: c.cell.alpha,
      beta_deg: c.cell.beta,
      gamma_deg: c.cell.gamma,
      volume_a3: c.cell.volume,
      z: c.cell.z,
      formula_sum: c.cell.formulaSum,
      nsites: c.nsites,
    },
    rust_bvse_transport: {
      ea_1d_ev: c.ea1d,
      ea_2d_ev: c.ea2d,
      ea_3d_ev: c.ea3d,
      bottleneck_r_1d_a: c.rb1d,
      bottleneck_r_2d_a: c.rb2d,
      bottleneck_r_3d_a: c.rb3d,
      cavity_r_max_a: c.rCav,
      accessible_volume_0p5ev_frac: c.vAcc05,
      li_li_min_dist_a: c.liLiMin,
    },
    stability_and_safety: {
      dft_e_hull_ev_atom: c.eHullEv,
      dft_band_gap_ev: c.bandGapEv,
      h2s_free: true,
      air_stability_tier: c.airTier,
      electrochemical_window_v: [c.vRed, c.vOx],
      earth_abundant: c.earthAbundant,
    },
    physmlip_host_ensemble: {
      pred_log10_sigma_rt: c.predLogSigma,
      pred_log10_sigma_std: c.predLogSigmaStd,
      pred_ea_ev: c.predEaEv,
    },
  };
  triggerDownload(
    `${c.id}_${c.formulaAscii.replace(/[^A-Za-z0-9]/g, '')}.json`,
    JSON.stringify(payload, null, 2) + '\n',
    'application/json;charset=utf-8'
  );
}
