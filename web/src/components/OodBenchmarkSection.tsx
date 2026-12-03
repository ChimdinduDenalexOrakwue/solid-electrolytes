import { useState } from 'react';
import rawBenchmarks from '../data/benchmarks.json';
import type { BenchmarkData } from '../data/types.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

const BENCHMARKS = rawBenchmarks as unknown as BenchmarkData;

interface PlainCardMeta {
  title: string;
  cohortShort: string;
  summary: string;
  detailTip: string;
}

const PLAIN_CARD_META: Record<string, PlainCardMeta> = {
  'proto-ood': {
    title: 'Held-out crystal families',
    cohortShort: 'n = 285',
    summary:
      '3D physics stays positive on heuristic crystal-family folds (+0.243 R²) and stricter StructureMatcher holdouts (+0.203; Fusion +0.195). Pure AI drops below zero.',
    detailTip:
      'The +0.243 R² comes from 8-fold heuristic crystal-family folds (18 families, 0 shared element mixes; p = 0.0002, grouped p ≤ 0.0012), which still leave cross-fold structural analogues. Merging all analogues under StructureMatcher (14 groups, 0 cross-fold matches) gives R² = +0.203 for 3D physics and +0.195 for PhysMLIP Fusion. All pure AI models stay negative (CHGNet −0.084, CGCNN −0.289, Magpie −0.536 to −0.643).',
  },
  'chemsys-ood': {
    title: 'New element mixes (known shapes)',
    cohortShort: 'n = 285',
    summary:
      'On held-out chemical families, pairing 3D physics with MLIP features lowers error from 1.415 (physics alone) to 1.380 and beats CHGNet (1.455).',
    detailTip:
      '5-fold holdout across 135 chemical-system groups (n = 285 uncensored). Combining 3D physics with invariant MLIP features (PhysMLIP: R² = +0.557, MAE 1.380) lowers error below 3D physics alone (1.415; two-sided p = 0.0304, grouped p_grp = 0.0744; full n = 321: p = 0.0024, p_grp = 0.0256) and standalone CHGNet (1.455). Two composition-heavy ablations score lower MAE here (PhysMLIP + Magpie 1.347, Naive 960-D 1.349), with lower R² on held-out crystal families.',
  },
  'ea-ood': {
    title: 'Lab hop-energy barrier (Eₐ)',
    cohortShort: 'n = 167',
    summary: 'PhysMLIP predicts real lab energy barriers best on held-out crystal families.',
    detailTip:
      'Strictly provenance-conflict-free OBELiX–Laskowski cohort (n = 167 across 101 chemical systems; 36 conflicting entries excluded). PhysMLIP leads (MAE 0.179 eV, ρ = +0.728, R² = +0.328; p ≤ 0.0016, p_grp ≤ 0.0100 vs. all pure ML/GNN/MLIP baselines); Physics-Only is close behind (0.184 eV, ρ = +0.700, R² = +0.292; p ≤ 0.0084, p_grp ≤ 0.0272). StructureMatcher OOD holds PhysMLIP at 0.179 eV, ρ = +0.711, R² = +0.318.',
  },
  'nonsulfide-ood': {
    title: 'Sulfur-free held-out families',
    cohortShort: 'n = 191',
    summary: '3D physics still ranks sulfur-free crystals cleanly where CHGNet flattens.',
    detailTip:
      'Non-sulfide subset (n = 191 uncensored) under 8-fold crystal-family holdout: Physics-Only achieves ρ = +0.418, MAE 2.089 (PhysMLIP ρ = +0.386, MAE 2.179) vs. CHGNet ρ = +0.060, CGCNN ρ = +0.005, and Magpie ρ = −0.238.',
  },
};

export function OodBenchmarkSection() {
  const [techOpen, setTechOpen] = useState(false);
  const models = BENCHMARKS.oodCliffModels;

  // Desktop diverging bar SVG geometry (716 x 288)
  // Range: R^2 from -0.60 to +0.35 centered on R^2 = 0.0
  const dW = 716;
  const dH = 288;
  const dLabelW = 198;
  const dRightPad = 86;
  const dPlotLeft = dLabelW;
  const dPlotW = dW - dPlotLeft - dRightPad;
  const rMin = -0.6;
  const rMax = 0.35;
  const dX = (val: number) => dPlotLeft + ((val - rMin) / (rMax - rMin)) * dPlotW;
  const dZeroX = dX(0);

  // Mobile diverging bar SVG geometry (326 x 206)
  const mW = 326;
  const mH = 206;
  const mLabelW = 114;
  const mRightPad = 48;
  const mPlotLeft = mLabelW;
  const mPlotW = mW - mPlotLeft - mRightPad;
  const mX = (val: number) => mPlotLeft + ((val - rMin) / (rMax - rMin)) * mPlotW;
  const mZeroX = mX(0);

  const ticks = [-0.6, -0.4, -0.2, 0.0, 0.2];

  const formatSignedR2 = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(3)}`;

  return (
    <section id="ood-benchmark" className="band-section">
      <div className="container">
        <div className="section-header-row">
          <div className="heading-with-tip">
            <h2 className="section-title">Why standard AI fails on unfamiliar crystal shapes</h2>
            <InfoTooltip
              ariaLabel="About 8-fold crystal-family and StructureMatcher unseen-shape validation"
              content="Official OBELiX splits share 100% of crystal families between train and test (14/14 in 599 rows; 12/12 in 321 CIFs). Our primary 8-fold split holds out 18 heuristic crystal families and all shared element mixes (R² = +0.243; fold training mean = −0.124), though cross-fold structural analogues still remain. Merging all analogues with StructureMatcher (14 groups, 0 cross-fold matches) gives R² = +0.203 for 3D physics and +0.195 for PhysMLIP Fusion, while every pure AI baseline stays negative (−0.084 to −0.643)."
            />
          </div>
          <span className="plate-meta mono">
            8-fold crystal-family OOD · n = {BENCHMARKS.nEvalProtoUnc} · p = {BENCHMARKS.bootstrapP.toFixed(4)}
          </span>
        </div>
        <p className="section-intro">
          Standard AI looks strong when test crystals share shapes seen in training. On held-out crystal families, pure AI drops below zero while 3D lithium-path physics stays positive, even under stricter structural-analogue holdouts.
        </p>

        <div className="ood-grid">
          {/* Left Card: Horizontal Diverging Bar Chart centered at R^2 = 0.0 */}
          <div className="plate ood-chart-card">
            <div className="bench-card-header">
              <div>
                <h3 className="bench-card-title">
                  Held-Out Crystal Families (8-Fold OOD)
                </h3>
                <p className="bench-card-sub">
                  R² across 18 crystal families: above 0 beats the average. Below 0 is worse.{' '}
                  <span className="plate-meta mono">(dashed: fold mean −0.124)</span>
                </p>
              </div>
            </div>

            {/* Desktop SVG (716 x 288) */}
            <div className="desktop-only-block ood-svg-wrap">
              <svg
                viewBox={`0 0 ${dW} ${dH}`}
                width="100%"
                style={{ display: 'block' }}
                role="img"
                aria-label="Diverging horizontal bar chart showing positive R-squared for 3D Transport Physics (+0.243), Physics-Informed MLIP (+0.221), and Unfitted Physics Phi_0 (+0.154) versus negative R-squared relative to pooled mean for CHGNet (-0.026), MACE-MP-0 (-0.150), CGCNN-3D (-0.415), and Magpie RF (-0.539), with dashed fold-training-mean reference at -0.124"
              >
                {/* Background subtle bands */}
                <rect x={dPlotLeft} y="22" width={dZeroX - dPlotLeft} height="238" fill="#FAF0ED" fillOpacity="0.45" />
                <rect x={dZeroX} y="22" width={dPlotLeft + dPlotW - dZeroX} height="238" fill="#EBF6F2" fillOpacity="0.45" />

                {/* Top zone tags */}
                <text x={dPlotLeft + 8} y="15" fill="#A63923" fontSize="9.5" fontWeight="600" letterSpacing="0.05em" fontFamily="IBM Plex Mono, monospace">
                  WORSE THAN AVERAGE (R² &lt; 0)
                </text>
                <text x={dZeroX + 8} y="15" fill="#16735B" fontSize="9.5" fontWeight="600" letterSpacing="0.05em" fontFamily="IBM Plex Mono, monospace">
                  BETTER THAN AVERAGE (R² &gt; 0)
                </text>

                {/* Vertical ticks */}
                {ticks.map((t) => (
                  <g key={`dt-${t}`}>
                    <line
                      x1={dX(t)}
                      y1="22"
                      x2={dX(t)}
                      y2="260"
                      stroke={t === 0 ? '#14181F' : '#DFDDD5'}
                      strokeWidth={t === 0 ? '1.35' : '0.85'}
                      strokeDasharray={t === 0 ? undefined : '2.5 2.5'}
                    />
                    <text
                      x={dX(t)}
                      y="278"
                      textAnchor="middle"
                      fill={t === 0 ? '#14181F' : '#646E7D'}
                      fontSize="10"
                      fontWeight={t === 0 ? '600' : '400'}
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {t === 0 ? '0.0' : t > 0 ? `+${t.toFixed(1)}` : `−${Math.abs(t).toFixed(1)}`}
                    </text>
                  </g>
                ))}

                {/* Fold-training-mean baseline line (R^2 = -0.124) */}
                <line
                  x1={dX(BENCHMARKS.foldTrainMeanR2)}
                  y1="22"
                  x2={dX(BENCHMARKS.foldTrainMeanR2)}
                  y2="260"
                  stroke="#646E7D"
                  strokeWidth="1.15"
                  strokeDasharray="4 3"
                />

                {/* Dashed OOD Cliff Divider between physics and ML rows */}
                <line
                  x1="0"
                  y1="128"
                  x2={dW}
                  y2="128"
                  stroke="#C84B31"
                  strokeOpacity="0.45"
                  strokeWidth="1"
                  strokeDasharray="4 3"
                />

                {/* Bars */}
                {models.map((m, idx) => {
                  const rowY = idx < 3 ? 34 + idx * 31 : 140 + (idx - 3) * 31;
                  const barH = 16;
                  const isPos = m.r2 >= 0;
                  const xStart = isPos ? dZeroX : dX(m.r2);
                  const barW = Math.max(2, Math.abs(dX(m.r2) - dZeroX));
                  const valX = isPos ? xStart + barW + 8 : dZeroX + 8;

                  return (
                    <g key={m.key}>
                      <text
                        x={dLabelW - 12}
                        y={rowY + 12}
                        textAnchor="end"
                        fill={idx < 2 ? '#14181F' : '#47505E'}
                        fontSize="12"
                        fontWeight={idx < 2 ? '700' : '500'}
                        fontFamily="Instrument Sans, sans-serif"
                      >
                        {m.label}
                      </text>
                      {/* Squared 0px radius bar */}
                      <rect x={xStart} y={rowY} width={barW} height={barH} fill={m.color} />
                      <text
                        x={valX}
                        y={rowY + 12}
                        textAnchor="start"
                        fill={isPos ? '#16735B' : '#A63923'}
                        fontSize="11"
                        fontWeight="600"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {formatSignedR2(m.r2)}
                      </text>
                      <text
                        x={dW - 2}
                        y={rowY + 12}
                        textAnchor="end"
                        fill="#646E7D"
                        fontSize="9.8"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        MAE {m.mae.toFixed(3)}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>

            {/* Mobile SVG (326 x 206) */}
            <div className="mobile-only-block">
              <svg
                viewBox={`0 0 ${mW} ${mH}`}
                width="100%"
                style={{ display: 'block' }}
                role="img"
                aria-label="Mobile OOD R-squared cliff chart comparing Rust 3D transport physics against ML baselines"
              >
                <rect x={mPlotLeft} y="16" width={mZeroX - mPlotLeft} height="166" fill="#FAF0ED" fillOpacity="0.45" />
                <rect x={mZeroX} y="16" width={mPlotLeft + mPlotW - mZeroX} height="166" fill="#EBF6F2" fillOpacity="0.45" />
                {[-0.4, 0.0, 0.2].map((t) => (
                  <g key={`mt-${t}`}>
                    <line
                      x1={mX(t)}
                      y1="16"
                      x2={mX(t)}
                      y2="182"
                      stroke={t === 0 ? '#14181F' : '#DFDDD5'}
                      strokeWidth={t === 0 ? '1.15' : '0.75'}
                    />
                    <text
                      x={mX(t)}
                      y="197"
                      textAnchor="middle"
                      fill="#646E7D"
                      fontSize="8.5"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {t === 0 ? '0.0' : t > 0 ? `+${t.toFixed(1)}` : `−${Math.abs(t).toFixed(1)}`}
                    </text>
                  </g>
                ))}
                <line
                  x1={mX(BENCHMARKS.foldTrainMeanR2)}
                  y1="16"
                  x2={mX(BENCHMARKS.foldTrainMeanR2)}
                  y2="182"
                  stroke="#646E7D"
                  strokeWidth="1"
                  strokeDasharray="3 2.5"
                />
                <line x1="0" y1="88" x2={mW} y2="88" stroke="#C84B31" strokeOpacity="0.45" strokeWidth="0.9" strokeDasharray="3 2" />
                {models.map((m, idx) => {
                  const rowY = idx < 3 ? 22 + idx * 21 : 95 + (idx - 3) * 21;
                  const barH = 12;
                  const isPos = m.r2 >= 0;
                  const xStart = isPos ? mZeroX : mX(m.r2);
                  const barW = Math.max(2, Math.abs(mX(m.r2) - mZeroX));
                  const shortName = m.label
                    .replace('3D Transport Physics', '3D Physics')
                    .replace('Physics-Informed MLIP', 'PhysMLIP')
                    .replace('Unfitted Physics Φ₀ (1D)', 'Unfitted Φ₀')
                    .replace('CHGNet v0.3.0', 'CHGNet');

                  return (
                    <g key={`m-${m.key}`}>
                      <text
                        x={mLabelW - 7}
                        y={rowY + 9.5}
                        textAnchor="end"
                        fill={idx < 2 ? '#14181F' : '#47505E'}
                        fontSize="9.5"
                        fontWeight={idx < 2 ? '700' : '500'}
                        fontFamily="Instrument Sans, sans-serif"
                      >
                        {shortName}
                      </text>
                      <rect x={xStart} y={rowY} width={barW} height={barH} fill={m.color} />
                      <text
                        x={mW - 2}
                        y={rowY + 9.5}
                        textAnchor="end"
                        fill={isPos ? '#16735B' : '#A63923'}
                        fontSize="9.2"
                        fontWeight="600"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {formatSignedR2(m.r2)}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>

            <div className="chart-takeaway-bar">
              <strong>Bottom line:</strong> 3D lithium-path physics stays positive on heuristic crystal-family folds (R² = +0.243) and on the stricter StructureMatcher structural-analogue holdout (R² = +0.203; Fusion +0.195). Pure AI models drop below zero on both (p = 0.0002).
            </div>
          </div>

          {/* Right Companion Card: Four Strict Generalization Tests */}
          <div className="plate ood-summary-card">
            <div className="bench-card-header">
              <div className="plate-title-with-tip">
                <h3 className="bench-card-title">Four Strict Generalization Tests</h3>
                <InfoTooltip
                  align="right"
                  ariaLabel="About bootstrap tests and strict crystal holdouts"
                  content="Every p-value uses two-sided paired 5,000-bootstrap resampling (seed = 2026) plus whole-chemical-system grouped checks across 135 chemical systems in n = 285 (161 in full n = 321). Open Technical details below for full tables and tolerances."
                />
              </div>
              <span className="plate-meta mono">OBELiX + Laskowski</span>
            </div>

            <div className="ood-companion-list">
              {BENCHMARKS.companionCards.map((card) => {
                const plain = PLAIN_CARD_META[card.id];
                return (
                  <div key={card.id} className={`ood-companion-item tone-${card.tone}`}>
                    <div className="ood-companion-head">
                      <span className="ood-companion-title-wrap">
                        <span className="ood-companion-title">{plain ? plain.title : card.title}</span>
                        <InfoTooltip
                          align="right"
                          ariaLabel={`Technical details for ${plain ? plain.title : card.title}`}
                          content={plain ? plain.detailTip : card.comparison}
                        />
                      </span>
                      <span className="ood-companion-cohort mono">
                        {plain ? plain.cohortShort : card.cohort}
                      </span>
                    </div>
                    <div className={`ood-companion-stat mono tone-${card.tone}`}>
                      {card.primaryStat}
                    </div>
                    <div className="ood-companion-summary">
                      {plain ? plain.summary : card.comparison}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Collapsible Technical Details & Statistical Caveats Drawer */}
        <div className="tech-drawer-card">
          <button
            type="button"
            className="drawer-trigger tech-drawer-trigger"
            aria-expanded={techOpen}
            onClick={() => setTechOpen((v) => !v)}
          >
            <span className="tech-drawer-label">
              <span className="mono tech-drawer-kicker">TECHNICAL DETAILS</span>
              <span className="tech-drawer-sub">
                BVSE solver, OBELiX disorder stats, StructureMatcher tolerances &amp; exact p-values
              </span>
            </span>
            <span className="drawer-icon" aria-hidden="true">
              {techOpen ? '−' : '+'}
            </span>
          </button>

          {techOpen && (
            <div className="drawer-body">
              <div className="tech-details-grid">
                <div>
                  <div className="glossary-term">Rust 3D BVSE &amp; Disorder Handling</div>
                  <div className="glossary-def">
                    Our pure-Rust engine computes Adams–Rao softBV energy grids weighted by partial site occupancies, then runs exact ℤ³ winding-vector Union-Find percolation. It solves all 321/321 OBELiX crystals (including 249/321 disordered CIFs where ordered tools fail) and all 534 DFT crystals with 0 NaNs (r = 0.9942, ρ = 0.9894, median |ΔEₐ| = 0.0278 eV vs. BVlain).
                  </div>
                </div>
                <div>
                  <div className="glossary-term">OBELiX Audit &amp; StructureMatcher Check</div>
                  <div className="glossary-def">
                    Public OBELiX CIFs apply symmetry-preserving coordinate perturbations and include 61/321 close-match entries; official splits share 14/14 prototypes (12/12 in 321 CIFs). Our 18-family heuristic split (R² = +0.243) still contains 1 raw and 21 ordered cross-fold structural-analogue pairs. Merging all raw and ordered pymatgen StructureMatcher(ltol=0.15, stol=0.20, angle_tol=4) analogues yields 14 indivisible groups (catching Li₃N ↔ Li₃P at RMS 0.0100), where Physics-Only (R² = +0.203, MAE 2.048) and PhysMLIP Fusion (R² = +0.195, MAE 2.065) stay positive while all pure AI baselines stay negative (−0.084 to −0.643).
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Exact Paired &amp; Grouped Bootstrap p-Values</div>
                  <div className="glossary-def">
                    Two-sided 5,000-bootstrap tests (seed = 2026) on Prototype-OOD (n = 285, 135 chemsys groups) confirm PhysMLIP beats every pure ML/GNN/MLIP baseline at p = 0.0002 (grouped p_grp ≤ 0.0012). On Chemsys-OOD (n = 285), PhysMLIP beats Physics-Only at p = 0.0304 (p_grp = 0.0744; full n = 321, 161 groups: p = 0.0024, p_grp = 0.0256).
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Conflict-Free Activation Energy (n = 167)</div>
                  <div className="glossary-def">
                    Strict provenance matching between OBELiX and Laskowski excludes 36 entries with space-group, ICSD, or conductivity mismatches, leaving 167 clean crystals across 101 chemical systems. On unseen shapes, PhysMLIP achieves MAE 0.179 eV, ρ = +0.728, R² = +0.328 (p ≤ 0.0016, p_grp ≤ 0.0100 vs. every pure ML baseline) and Physics-Only reaches 0.184 eV, ρ = +0.700, R² = +0.292 (p ≤ 0.0084, p_grp ≤ 0.0272).
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
