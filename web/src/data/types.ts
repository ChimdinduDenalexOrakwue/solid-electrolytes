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
    term: '3D Lithium Path Map (BVSE)',
    definition:
      'A 3D energy map showing where lithium ions (Li⁺) fit comfortably inside a solid crystal. Deep valleys are resting spots; hills between valleys show how hard it is to hop.',
  },
  {
    term: '3D Hop Barrier (Eₐ)',
    definition:
      'The lowest energy hill a Li⁺ ion must climb to travel across all three sides of a crystal. Lower barriers mean faster lithium flow. In our 305-crystal screen, 231 pass the 3D cutoff (≤ 0.85 eV) and 74 qualify via 1D channels (Eₐ,1D ≤ 0.60 eV).',
  },
  {
    term: 'Tunnel Width (Bottleneck Radius)',
    definition:
      'The narrowest pinch point along the 3D lithium tunnel, measured in Ångströms (1 Å = 0.1 nm). Wider pinch points give lithium ions more room to squeeze past nearby atoms.',
  },
  {
    term: 'DFT Hull Energy (E_hull)',
    definition:
      'A 0 K DFT screening score showing how close a crystal sits to the lowest-energy phase. Our cutoff is E_hull ≤ 0.05 eV/atom (51 on the hull, 254 metastable)—a model screen, not lab proof of stability.',
  },
  {
    term: 'DFT Band Gap (E_g)',
    definition:
      'A calculated electronic energy gap from DFT (PBE). Our screen keeps crystals with E_g ≥ 2.0 eV to favor wide-gap hosts—a model cutoff, not lab proof of electron blocking.',
  },
  {
    term: 'Estimated Handling Tiers',
    definition:
      'Rule-based moisture estimates across the 305 H₂S-free crystals—not lab stability tests: 124 estimated ambient-air (oxides, fluorides), 95 estimated dry-room (chlorides), and 86 estimated inert (bromides, iodides, borohydrides).',
  },
  {
    term: 'PhysMLIP',
    definition:
      'Our combined model that pairs 3D lithium-path physics with compact atomic-force signals from pretrained AI models (CHGNet and MACE-MP-0).',
  },
  {
    term: 'Estimated Voltage Window',
    definition:
      'A rule-based check of what battery voltages a crystal can handle (vs. Li/Li⁺) without breaking down at the anode or high-voltage cathode. It is a fast screen, not a lab test.',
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
  if (ea3d <= 0.5) return { label: 'Low-barrier 3D path', tone: 'cobalt' };
  if (ea3d <= 0.85) return { label: 'Above 0.50 eV target', tone: 'terracotta' };
  return { label: '1D-channel route', tone: 'terracotta' };
}

export function formatGapVerdict(eg: number): { label: string; tone: 'cobalt' | 'pine' } {
  if (eg >= 3.5) return { label: 'Wide DFT gap', tone: 'cobalt' };
  return { label: 'DFT gap ≥ 2 eV', tone: 'pine' };
}

export function formatHullEv(ev: number): string {
  if (ev === 0) return '0.000';
  if (ev < 0.0005) return ev.toFixed(5);
  return ev.toFixed(3);
}

export function formatHullMev(mev: number): string {
  if (mev === 0) return '0';
  if (mev < 0.5) return mev.toFixed(1);
  return mev.toFixed(0);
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
