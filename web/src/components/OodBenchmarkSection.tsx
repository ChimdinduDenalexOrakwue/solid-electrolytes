import rawBenchmarks from '../data/benchmarks.json';
import type { BenchmarkData } from '../data/types.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

const BENCHMARKS = rawBenchmarks as unknown as BenchmarkData;

export function OodBenchmarkSection() {
  const models = BENCHMARKS.oodCliffModels;

  // Desktop diverging bar SVG geometry (716 x 296)
  // Range: R^2 from -0.60 to +0.35 centered on R^2 = 0.0
  const dW = 716;
  const dH = 296;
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
            <h2 className="section-title">What happens on unseen crystal structures?</h2>
            <InfoTooltip
              ariaLabel="About strict 8-fold unseen crystal structure and chemical system validation"
              content="Primary 8-fold OOD splits on OBELiX (public CIFs with symmetry-preserving coordinate perturbations and 61/321 close-match entries) group structures by 18 heuristic crystal-family labels while excluding any shared chemical system (out-of-fold R² = 0 uses the pooled evaluation mean; fold training mean yields −0.124). A stricter 8-fold pymatgen StructureMatcher anonymous structural-analogue sensitivity (14 merged groups, zero cross-fold analogues incl. Li₃N ↔ Li₃P) confirms positive physics generalization (R² = +0.203 / +0.195 vs. CHGNet −0.084, CGCNN −0.289, Magpie −0.536 to −0.643)."
            />
          </div>
          <span className="plate-meta mono">
            8-fold Unseen Structures &amp; Chemical Systems · n = {BENCHMARKS.nEvalProtoUnc} · p = {BENCHMARKS.bootstrapP.toFixed(4)}
          </span>
        </div>

        <div className="ood-grid">
          {/* Left Card: Horizontal Diverging Bar Chart centered at R^2 = 0.0 */}
          <div className="plate ood-chart-card">
            <div className="bench-card-header">
              <h3 className="bench-card-title">
                The Structural Generalization Cliff · Unseen-Structure R²
              </h3>
              <span className="plate-meta mono">pooled mean R² = 0 · dashed: fold mean −0.124</span>
            </div>

            {/* Desktop SVG (716 x 296) */}
            <div className="desktop-only-block">
              <svg
                viewBox={`0 0 ${dW} ${dH}`}
                width="100%"
                style={{ display: 'block' }}
                role="img"
                aria-label="Diverging horizontal bar chart showing positive R-squared for 3D Transport Physics (+0.243), Physics-Informed MLIP (+0.221), and Unfitted Physics Phi_0 (+0.154) versus negative R-squared relative to pooled mean for CHGNet (-0.026), MACE-MP-0 (-0.150), CGCNN-3D (-0.415), and Magpie RF (-0.539), with dashed fold-training-mean reference at -0.124"
              >
                {/* Background subtle bands */}
                <rect x={dPlotLeft} y="24" width={dZeroX - dPlotLeft} height="240" fill="#FAF0ED" fillOpacity="0.45" />
                <rect x={dZeroX} y="24" width={dPlotLeft + dPlotW - dZeroX} height="240" fill="#EBF6F2" fillOpacity="0.45" />

                {/* Top zone tags */}
                <text x={dPlotLeft + 8} y="16" fill="#A63923" fontSize="9.5" fontWeight="600" letterSpacing="0.05em" fontFamily="IBM Plex Mono, monospace">
                  NEGATIVE R² · BELOW POOLED MEAN
                </text>
                <text x={dZeroX + 8} y="16" fill="#16735B" fontSize="9.5" fontWeight="600" letterSpacing="0.05em" fontFamily="IBM Plex Mono, monospace">
                  POSITIVE R² · GENERALIZES
                </text>

                {/* Vertical ticks */}
                {ticks.map((t) => (
                  <g key={`dt-${t}`}>
                    <line
                      x1={dX(t)}
                      y1="24"
                      x2={dX(t)}
                      y2="264"
                      stroke={t === 0 ? '#14181F' : '#DFDDD5'}
                      strokeWidth={t === 0 ? '1.35' : '0.85'}
                      strokeDasharray={t === 0 ? undefined : '2.5 2.5'}
                    />
                    <text
                      x={dX(t)}
                      y="282"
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
                  y1="24"
                  x2={dX(BENCHMARKS.foldTrainMeanR2)}
                  y2="264"
                  stroke="#646E7D"
                  strokeWidth="1.15"
                  strokeDasharray="4 3"
                />

                {/* Dashed OOD Cliff Divider between physics and ML rows */}
                <line
                  x1="0"
                  y1="130"
                  x2={dW}
                  y2="130"
                  stroke="#C84B31"
                  strokeOpacity="0.45"
                  strokeWidth="1"
                  strokeDasharray="4 3"
                />

                {/* Bars */}
                {models.map((m, idx) => {
                  const rowY = idx < 3 ? 36 + idx * 31 : 142 + (idx - 3) * 31;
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
          </div>

          {/* Right Companion Card: Across All Generalization Tests */}
          <div className="plate ood-summary-card">
            <div className="bench-card-header">
              <div className="plate-title-with-tip">
                <h3 className="bench-card-title">All Generalization Tests</h3>
                <InfoTooltip
                  align="right"
                  ariaLabel="About PhysMLIP, two-sided bootstrap tests, and activation energy benchmarks"
                  content="All p-values are conservative two-sided paired 5,000-bootstrap tests (seed=2026) across 135 unique chemical-system groups in uncensored n = 285 (161 in full n = 321). On chemical-system holdout (n = 285), PhysMLIP improves MAE over 3D physics alone at sample-level two-sided p = 0.030, attenuating to grouped sensitivity p = 0.074 (full n = 321: p = 0.0024, grouped p = 0.026). Activation energies use the strictly provenance-conflict-free OBELiX–Laskowski cohort (n = 167, zero space-group/ICSD/conductivity conflicts; StructureMatcher OOD sensitivity: 0.179 eV MAE, ρ = +0.711, R² = +0.318)."
                />
              </div>
              <span className="plate-meta mono">5,000-bootstrap</span>
            </div>

            <div className="ood-companion-list">
              {BENCHMARKS.companionCards.map((card) => (
                <div key={card.id} className={`ood-companion-item tone-${card.tone}`}>
                  <div className="ood-companion-head">
                    <span className="ood-companion-title">{card.title}</span>
                    <span className="ood-companion-cohort mono">{card.cohort}</span>
                  </div>
                  <div className={`ood-companion-stat mono tone-${card.tone}`}>
                    {card.primaryStat}
                  </div>
                  <div className="ood-companion-comp mono">{card.comparison}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
