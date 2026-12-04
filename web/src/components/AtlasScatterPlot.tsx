import { useMemo, useState } from 'react';
import { formatHullMev, type Candidate } from '../data/types.ts';

interface AtlasScatterPlotProps {
  allCandidates: ReadonlyArray<Candidate>;
  filteredIds: ReadonlySet<string>;
  selected: Candidate;
  maxBarrier: number;
  onSelect: (c: Candidate) => void;
}

const X_MIN = 0.15;
const X_MAX = 0.85;
const Y_MIN = 0;
const Y_MAX = 50;

function tierColor(tier: 1 | 2 | 3): string {
  if (tier === 3) return '#16735B';
  if (tier === 2) return '#2457C5';
  return '#7D8796';
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function AtlasScatterPlot({
  allCandidates,
  filteredIds,
  selected,
  maxBarrier,
  onSelect,
}: AtlasScatterPlotProps) {
  const [hovered, setHovered] = useState<Candidate | null>(null);

  const visiblePoints = useMemo(
    () =>
      allCandidates.filter(
        (c) => (c.ea3d >= X_MIN - 0.08 && c.ea3d <= X_MAX) || c.id === selected.id
      ),
    [allCandidates, selected.id]
  );

  // Desktop plot geometry (1192 x 282)
  const dW = 1192;
  const dH = 282;
  const dPad = { top: 26, right: 28, bottom: 44, left: 66 };
  const dPlotW = dW - dPad.left - dPad.right;
  const dPlotH = dH - dPad.top - dPad.bottom;

  const dX = (ea: number) => dPad.left + ((clamp(ea, X_MIN, X_MAX) - X_MIN) / (X_MAX - X_MIN)) * dPlotW;
  const dY = (hullMev: number) => dPad.top + (1 - (clamp(hullMev, Y_MIN, Y_MAX) - Y_MIN) / (Y_MAX - Y_MIN)) * dPlotH;

  // Mobile plot geometry (326 x 162)
  const mW = 326;
  const mH = 162;
  const mPad = { top: 18, right: 12, bottom: 30, left: 36 };
  const mPlotW = mW - mPad.left - mPad.right;
  const mPlotH = mH - mPad.top - mPad.bottom;

  const mX = (ea: number) => mPad.left + ((clamp(ea, X_MIN, X_MAX) - X_MIN) / (X_MAX - X_MIN)) * mPlotW;
  const mY = (hullMev: number) => mPad.top + (1 - (clamp(hullMev, Y_MIN, Y_MAX) - Y_MIN) / (Y_MAX - Y_MIN)) * mPlotH;

  const xTicks = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85];
  const mXTicks = [0.2, 0.4, 0.6, 0.8];
  const yTicks = [0, 10, 20, 30, 40, 50];
  const mYTicks = [0, 20, 50];

  const selDx = dX(selected.ea3d);
  const selDy = dY(selected.eHullMev);
  const selLabelText = `${selected.formula} · ${selected.ea3d.toFixed(3)} eV`;
  const selLabelW = Math.max(134, selLabelText.length * 6.8 + 18);
  const placeSelLeft = selDx + selLabelW + 22 > dW - dPad.right;
  const selBoxX = placeSelLeft ? selDx - selLabelW - 14 : selDx + 14;
  const selBoxY = clamp(selDy - 24, dPad.top + 4, dPad.top + dPlotH - 28);

  const selMx = mX(selected.ea3d);
  const selMy = mY(selected.eHullMev);
  const mLabelText = `${selected.formula} · ${selected.ea3d.toFixed(2)} eV`;
  const mLabelW = Math.max(98, mLabelText.length * 5.2 + 12);
  const mBoxX = clamp(
    selMx + 10 + mLabelW > mW - 8 ? selMx - mLabelW - 10 : selMx + 10,
    mPad.left + 2,
    mW - mLabelW - 4
  );
  const mBoxY = clamp(selMy - 18, mPad.top + 2, mPad.top + mPlotH - 22);

  const showCutoffLine = maxBarrier < 0.86;

  const highBarrierActiveCount = useMemo(
    () => allCandidates.filter((c) => filteredIds.has(c.id) && c.ea3d > X_MAX).length,
    [allCandidates, filteredIds]
  );

  return (
    <div className="scatter-plate">
      <div className="scatter-legend-bar">
        <div className="scatter-legend-group">
          <span className="scatter-legend-item">
            <span className="legend-sq pine" />
            <span>Est. ambient air (124)</span>
          </span>
          <span className="scatter-legend-item">
            <span className="legend-sq cobalt" />
            <span>Est. dry-room (95)</span>
          </span>
          <span className="scatter-legend-item">
            <span className="legend-sq slate" />
            <span>Est. inert (86, H₂S-free)</span>
          </span>
          <span className="scatter-legend-item desktop-only-inline-flex">
            <span className="legend-sq pareto" />
            <span>
              Best zone (E<sub>a</sub> ≤ 0.45 eV, E<sub>hull</sub> ≤ 20 meV/atom)
            </span>
          </span>
        </div>
        <span className="scatter-active-count mono">
          {filteredIds.size} / {allCandidates.length} active
          {highBarrierActiveCount > 0 ? ` · ${highBarrierActiveCount} 1D-channel (> 0.85 eV 3D) in table` : ''}
        </span>
      </div>

      {/* Desktop Scatter SVG (1192 x 282) */}
      <div className="desktop-only-block">
        <svg
          viewBox={`0 0 ${dW} ${dH}`}
          width="100%"
          style={{ display: 'block' }}
          role="img"
          aria-label="Interactive scatter plot of DFT energy above hull versus Rust 3D BVSE percolation barrier across computationally screened non-sulfide solid electrolyte candidates up to 0.85 eV"
        >
          {/* Plot background */}
          <rect
            x={dPad.left}
            y={dPad.top}
            width={dPlotW}
            height={dPlotH}
            fill="#FAF9F6"
            stroke="#DFDDD5"
            strokeWidth="1"
          />

          {/* Shaded Bottom-Left Pareto Target Zone: Ea <= 0.45 eV, Ehull <= 20 meV/at */}
          <rect
            x={dPad.left}
            y={dY(20)}
            width={dX(0.45) - dPad.left}
            height={dY(0) - dY(20)}
            fill="#EBF6F2"
            stroke="#16735B"
            strokeOpacity="0.45"
            strokeWidth="1"
            strokeDasharray="3.5 2.5"
          />
          <text
            x={dPad.left + 10}
            y={dY(20) + 15}
            fill="#16735B"
            fontSize="9.5"
            fontWeight="600"
            letterSpacing="0.06em"
            fontFamily="IBM Plex Mono, monospace"
          >
            BEST ZONE (LOW Eₐ + LOW E_hull)
          </text>

          {/* Grid lines */}
          {yTicks.map((t) => (
            <g key={`yg-${t}`}>
              <line
                x1={dPad.left}
                y1={dY(t)}
                x2={dW - dPad.right}
                y2={dY(t)}
                stroke="#EAE8E0"
                strokeWidth="1"
              />
              <text
                x={dPad.left - 10}
                y={dY(t) + 3.5}
                textAnchor="end"
                fill="#646E7D"
                fontSize="10.5"
                fontFamily="IBM Plex Mono, monospace"
              >
                {t}
              </text>
            </g>
          ))}
          {xTicks.map((t) => (
            <g key={`xg-${t}`}>
              <line
                x1={dX(t)}
                y1={dPad.top}
                x2={dX(t)}
                y2={dPad.top + dPlotH}
                stroke="#EAE8E0"
                strokeWidth="1"
              />
              <text
                x={dX(t)}
                y={dPad.top + dPlotH + 17}
                textAnchor="middle"
                fill="#646E7D"
                fontSize="10.5"
                fontFamily="IBM Plex Mono, monospace"
              >
                {t.toFixed(2)}
              </text>
            </g>
          ))}

          {/* Live Max Barrier cutoff hairline */}
          {showCutoffLine && (
            <g>
              <line
                x1={dX(maxBarrier)}
                y1={dPad.top}
                x2={dX(maxBarrier)}
                y2={dPad.top + dPlotH}
                stroke="#16735B"
                strokeWidth="1.25"
                strokeDasharray="4 3"
              />
              <rect
                x={clamp(dX(maxBarrier) - 38, dPad.left + 2, dW - dPad.right - 76)}
                y={dPad.top + 4}
                width="76"
                height="16"
                rx="2"
                fill="#FFFFFF"
                stroke="#16735B"
                strokeWidth="0.9"
              />
              <text
                x={clamp(dX(maxBarrier), dPad.left + 40, dW - dPad.right - 38)}
                y={dPad.top + 15}
                textAnchor="middle"
                fill="#16735B"
                fontSize="9"
                fontWeight="600"
                fontFamily="IBM Plex Mono, monospace"
              >
                Eₐ ≤ {maxBarrier.toFixed(2)}
              </text>
            </g>
          )}

          {/* Axis Labels */}
          <text
            x={dPad.left + dPlotW / 2}
            y={dH - 8}
            textAnchor="middle"
            fill="#47505E"
            fontSize="11.5"
            fontWeight="500"
            fontFamily="Instrument Sans, sans-serif"
          >
            3D Lithium Hop Barrier Eₐ (eV) ← easier for Li⁺ to move
          </text>
          <text
            x={16}
            y={dPad.top + dPlotH / 2}
            textAnchor="middle"
            fill="#47505E"
            fontSize="11"
            fontWeight="500"
            fontFamily="Instrument Sans, sans-serif"
            transform={`rotate(-90 16 ${dPad.top + dPlotH / 2})`}
          >
            DFT Hull Energy E_hull (meV/atom)
          </text>

          {/* Non-matching points first (dimmed, still clickable) */}
          {visiblePoints
            .filter((c) => !filteredIds.has(c.id) && c.id !== selected.id)
            .map((c) => (
              <circle
                key={c.id}
                cx={dX(c.ea3d)}
                cy={dY(c.eHullMev)}
                r={3.2}
                fill="#C7C4B8"
                fillOpacity={0.35}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHovered(c)}
                onMouseLeave={() => setHovered((h) => (h?.id === c.id ? null : h))}
                onClick={() => onSelect(c)}
              />
            ))}

          {/* Matching active points */}
          {visiblePoints
            .filter((c) => filteredIds.has(c.id) && c.id !== selected.id)
            .map((c) => {
              const isHov = hovered?.id === c.id;
              return (
                <circle
                  key={c.id}
                  cx={dX(c.ea3d)}
                  cy={dY(c.eHullMev)}
                  r={isHov ? 5.6 : 4.2}
                  fill={tierColor(c.airTier)}
                  fillOpacity={isHov ? 1 : 0.84}
                  stroke={isHov ? '#14181F' : '#FFFFFF'}
                  strokeWidth={isHov ? 1.5 : 0.9}
                  style={{ cursor: 'pointer' }}
                  onMouseEnter={() => setHovered(c)}
                  onMouseLeave={() => setHovered((h) => (h?.id === c.id ? null : h))}
                  onClick={() => onSelect(c)}
                />
              );
            })}

          {/* Selected Candidate Dark Reticle & Crisp Callout */}
          <g style={{ pointerEvents: 'none' }}>
            <rect
              x={selDx - 9}
              y={selDy - 9}
              width="18"
              height="18"
              fill="none"
              stroke="#14181F"
              strokeWidth="1.4"
            />
            <line x1={selDx - 13} y1={selDy} x2={selDx - 9} y2={selDy} stroke="#14181F" strokeWidth="1.2" />
            <line x1={selDx + 9} y1={selDy} x2={selDx + 13} y2={selDy} stroke="#14181F" strokeWidth="1.2" />
            <line x1={selDx} y1={selDy - 13} x2={selDx} y2={selDy - 9} stroke="#14181F" strokeWidth="1.2" />
            <line x1={selDx} y1={selDy + 9} x2={selDx} y2={selDy + 13} stroke="#14181F" strokeWidth="1.2" />
            <circle
              cx={selDx}
              cy={selDy}
              r={5.2}
              fill={tierColor(selected.airTier)}
              stroke="#14181F"
              strokeWidth="1.6"
            />
            <rect
              x={selBoxX}
              y={selBoxY}
              width={selLabelW}
              height="22"
              rx="2"
              fill="#14181F"
            />
            <text
              x={selBoxX + selLabelW / 2}
              y={selBoxY + 14.5}
              textAnchor="middle"
              fill="#FFFFFF"
              fontSize="10.2"
              fontWeight="600"
              fontFamily="IBM Plex Mono, monospace"
            >
              {selLabelText}
            </text>
          </g>

          {/* Hover Preview Tag (if hovering a different candidate) */}
          {hovered && hovered.id !== selected.id && (() => {
            const hx = dX(hovered.ea3d);
            const hy = dY(hovered.eHullMev);
            const txt = `${hovered.formula} · ${hovered.ea3d.toFixed(3)} eV · ${formatHullMev(hovered.eHullMev)} meV`;
            const w = Math.max(150, txt.length * 6.3 + 16);
            const bx = clamp(hx + 12 + w > dW - dPad.right ? hx - w - 12 : hx + 12, dPad.left + 4, dW - dPad.right - w - 4);
            const by = clamp(hy - 26, dPad.top + 4, dPad.top + dPlotH - 26);
            return (
              <g style={{ pointerEvents: 'none' }}>
                <rect x={bx} y={by} width={w} height="22" rx="2" fill="#FFFFFF" stroke="#14181F" strokeWidth="1.1" />
                <text
                  x={bx + w / 2}
                  y={by + 14.5}
                  textAnchor="middle"
                  fill="#14181F"
                  fontSize="9.8"
                  fontWeight="500"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  {txt}
                </text>
              </g>
            );
          })()}
        </svg>
      </div>

      {/* Mobile Scatter SVG (326 x 162) */}
      <div className="mobile-only-block">
        <svg
          viewBox={`0 0 ${mW} ${mH}`}
          width="100%"
          style={{ display: 'block' }}
          role="img"
          aria-label="Mobile scatter plot of DFT energy above hull versus 3D BVSE barrier"
        >
          <rect
            x={mPad.left}
            y={mPad.top}
            width={mPlotW}
            height={mPlotH}
            fill="#FAF9F6"
            stroke="#DFDDD5"
            strokeWidth="1"
          />
          <rect
            x={mPad.left}
            y={mY(20)}
            width={mX(0.45) - mPad.left}
            height={mY(0) - mY(20)}
            fill="#EBF6F2"
            stroke="#16735B"
            strokeOpacity="0.45"
            strokeWidth="0.9"
            strokeDasharray="2.5 2"
          />
          {mYTicks.map((t) => (
            <g key={`my-${t}`}>
              <line x1={mPad.left} y1={mY(t)} x2={mW - mPad.right} y2={mY(t)} stroke="#EAE8E0" strokeWidth="0.8" />
              <text
                x={mPad.left - 6}
                y={mY(t) + 3}
                textAnchor="end"
                fill="#646E7D"
                fontSize="8.5"
                fontFamily="IBM Plex Mono, monospace"
              >
                {t}
              </text>
            </g>
          ))}
          {mXTicks.map((t) => (
            <g key={`mx-${t}`}>
              <line x1={mX(t)} y1={mPad.top} x2={mX(t)} y2={mPad.top + mPlotH} stroke="#EAE8E0" strokeWidth="0.8" />
              <text
                x={mX(t)}
                y={mPad.top + mPlotH + 12}
                textAnchor="middle"
                fill="#646E7D"
                fontSize="8.5"
                fontFamily="IBM Plex Mono, monospace"
              >
                {t.toFixed(1)}
              </text>
            </g>
          ))}
          {showCutoffLine && (
            <line
              x1={mX(maxBarrier)}
              y1={mPad.top}
              x2={mX(maxBarrier)}
              y2={mPad.top + mPlotH}
              stroke="#16735B"
              strokeWidth="1"
              strokeDasharray="3 2"
            />
          )}
          <text
            x={mPad.left + mPlotW / 2}
            y={mH - 4}
            textAnchor="middle"
            fill="#47505E"
            fontSize="8.5"
            fontFamily="Instrument Sans, sans-serif"
          >
            3D Barrier Eₐ (eV) · Hull Energy (meV/atom)
          </text>
          {visiblePoints
            .filter((c) => !filteredIds.has(c.id) && c.id !== selected.id)
            .map((c) => (
              <circle
                key={c.id}
                cx={mX(c.ea3d)}
                cy={mY(c.eHullMev)}
                r={2.1}
                fill="#C7C4B8"
                fillOpacity={0.35}
                onClick={() => onSelect(c)}
              />
            ))}
          {visiblePoints
            .filter((c) => filteredIds.has(c.id) && c.id !== selected.id)
            .map((c) => (
              <circle
                key={c.id}
                cx={mX(c.ea3d)}
                cy={mY(c.eHullMev)}
                r={2.8}
                fill={tierColor(c.airTier)}
                fillOpacity={0.86}
                stroke="#FFFFFF"
                strokeWidth="0.6"
                onClick={() => onSelect(c)}
              />
            ))}
          <rect x={selMx - 6} y={selMy - 6} width="12" height="12" fill="none" stroke="#14181F" strokeWidth="1.2" />
          <circle cx={selMx} cy={selMy} r={3.6} fill={tierColor(selected.airTier)} stroke="#14181F" strokeWidth="1.2" />
          <rect x={mBoxX} y={mBoxY} width={mLabelW} height="17" rx="2" fill="#14181F" />
          <text
            x={mBoxX + mLabelW / 2}
            y={mBoxY + 11.5}
            textAnchor="middle"
            fill="#FFFFFF"
            fontSize="8"
            fontWeight="600"
            fontFamily="IBM Plex Mono, monospace"
          >
            {mLabelText}
          </text>
        </svg>
      </div>
    </div>
  );
}
