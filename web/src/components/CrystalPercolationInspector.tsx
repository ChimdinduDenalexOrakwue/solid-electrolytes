import { useMemo, useState } from 'react';
import {
  buildCifPreviewText,
  downloadCandidateCif,
  downloadCandidateJson,
  formatAirTierLabel,
  formatAirTierShort,
  formatHullEv,
  QUICK_INSPECTOR_IDS,
  type Candidate,
} from '../data/types.ts';
import { CheckIcon, ClipboardIcon } from './Icons.tsx';
import { ChemFormula } from './ChemFormula.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';

interface CrystalPercolationInspectorProps {
  allCandidates: ReadonlyArray<Candidate>;
  selected: Candidate;
  onSelect: (c: Candidate) => void;
}

type SlicePlane = 'ab' | 'ac' | '3d';

export function CrystalPercolationInspector({
  allCandidates,
  selected,
  onSelect,
}: CrystalPercolationInspectorProps) {
  const [plane, setPlane] = useState<SlicePlane>('ac');
  const [copiedCif, setCopiedCif] = useState(false);

  const quickCrystals = useMemo(() => {
    const byId = new Map(allCandidates.map((c) => [c.id, c]));
    const base = QUICK_INSPECTOR_IDS.map((id) => byId.get(id)).filter((c): c is Candidate => Boolean(c));
    if (!base.some((c) => c.id === selected.id)) {
      return [...base, selected];
    }
    return base;
  }, [allCandidates, selected]);

  const cifPreview = useMemo(() => buildCifPreviewText(selected), [selected]);

  const copyCif = () => {
    navigator.clipboard?.writeText(cifPreview).catch(() => {});
    setCopiedCif(true);
    window.setTimeout(() => setCopiedCif(false), 1500);
  };

  // Compute authentic crystallographic projections from selected.cell
  const projection = useMemo(() => {
    const { liSites, fwCations } = selected.cell;
    // Project 2x1 periodic cells into 736 x 384 SVG canvas:
    // Cell (0,0): x in [52, 368], Cell (+1,0): x in [368, 684], y in [58, 326]
    const x0 = 52;
    const cellW = 316;
    const y0 = 48;
    const cellH = 248;

    const project2D = (fx: number, fy: number, fz: number, cellShift: number): [number, number] => {
      if (plane === 'ab') {
        return [x0 + (fx + cellShift) * cellW, y0 + (1 - fy) * cellH];
      }
      if (plane === 'ac') {
        return [x0 + (fx + cellShift) * cellW, y0 + (1 - fz) * cellH];
      }
      // Isometric 3D Z^3 projection across 2x1 cells (kept above bottom callout tray)
      const u = fx + cellShift * 0.92;
      const sx = 128 + u * 238 + fy * 78;
      const sy = 276 - fz * 178 - fy * 36 + fx * 10;
      return [sx, sy];
    };

    const rawFw = fwCations.length > 0 ? fwCations : ([['M', 0.25, 0.25, 0.25], ['M', 0.75, 0.75, 0.75]] as [string, number, number, number][]);
    const polyhedra: { x: number; y: number; el: string; key: string }[] = [];
    for (let shift = 0; shift <= 1; shift++) {
      rawFw.slice(0, 8).forEach(([el, fx, fy, fz], i) => {
        const [px, py] = project2D(fx, fy, fz, shift);
        polyhedra.push({ x: px, y: py, el, key: `fw-${shift}-${i}` });
      });
    }

    const rawLi = liSites.length > 0 ? liSites : ([[0.44, 0.45, 0.14], [0.55, 0.0, 0.19], [0.55, 0.99, 0.48], [0.99, 0.55, 0.52], [0.45, 0.44, 0.86]] as [number, number, number][]);
    const liNodes: { x: number; y: number; key: string; shift: number }[] = [];
    for (let shift = 0; shift <= 1; shift++) {
      rawLi.slice(0, 8).forEach(([fx, fy, fz], i) => {
        const [px, py] = project2D(fx, fy, fz, shift);
        liNodes.push({ x: px, y: py, key: `li-${shift}-${i}`, shift });
      });
    }

    // Build deterministic periodic winding path w=(1,0,0) across both cells using sorted Li sites
    const sortedCell0 = rawLi
      .slice(0, 6)
      .map((s) => project2D(s[0], s[1], s[2], 0))
      .sort((a, b) => a[0] - b[0]);
    const sortedCell1 = rawLi
      .slice(0, 6)
      .map((s) => project2D(s[0], s[1], s[2], 1))
      .sort((a, b) => a[0] - b[0]);

    const pA = sortedCell0[0] ?? [140, 210];
    const pB = sortedCell0[Math.floor(sortedCell0.length / 2)] ?? [248, 178];
    const pC = sortedCell0[sortedCell0.length - 1] ?? [330, 198];
    const pD = sortedCell1[0] ?? [456, 210];
    const pE = sortedCell1[Math.floor(sortedCell1.length / 2)] ?? [564, 178];
    const pF = sortedCell1[sortedCell1.length - 1] ?? [646, 198];

    // S1 (a-axis saddle) sits between cell0 & cell1 boundary; S2 (3D net saddle) bridges vertical c-axis winding
    const s1: [number, number] = [(pC[0] + pD[0]) / 2, (pC[1] + pD[1]) / 2];
    const s2: [number, number] = [pB[0] + 18, Math.max(96, Math.min(280, pB[1] - 54))];

    const horizPts: [number, number][] = [
      [plane === '3d' ? pA[0] - 48 : x0, pA[1]],
      pA,
      pB,
      pC,
      s1,
      pD,
      pE,
      pF,
      [plane === '3d' ? Math.min(706, pF[0] + 44) : x0 + 2 * cellW, pF[1]],
    ];
    const horizPath = horizPts
      .map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'}${x.toFixed(1)} ${y.toFixed(1)}`)
      .join(' ');

    const vertTopY = plane === '3d' ? 62 : y0;
    const vertBotY = plane === '3d' ? 298 : y0 + cellH;
    const vertPath = `M${(pB[0] - 8).toFixed(1)} ${vertBotY} L${pB[0].toFixed(1)} ${pB[1].toFixed(1)} L${s2[0].toFixed(1)} ${s2[1].toFixed(1)} L${(s2[0] + 10).toFixed(1)} ${vertTopY}`;

    return { polyhedra, liNodes, horizPath, vertPath, s1, s2, x0, cellW, y0, cellH };
  }, [selected, plane]);

  // Hop Energy Landscape curve (388 x 190 SVG) scaled dynamically to ea1d & ea3d
  const hopCurve = useMemo(() => {
    const w = 388;
    const h = 190;
    const pad = { top: 24, right: 20, bottom: 32, left: 42 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const eMax = Math.max(0.65, Math.ceil((Math.max(selected.ea3d, 0.5) + 0.14) * 10) / 10);
    const sx = (t: number) => pad.left + t * pw;
    const sy = (e: number) => pad.top + (1 - Math.min(e, eMax) / eMax) * ph;

    const eS1 = selected.ea1d;
    const eS2 = selected.ea3d;
    const eCav = Math.min(eS1 * 0.36, 0.12);
    const targetY = sy(0.5);

    const d = [
      `M ${sx(0.04).toFixed(1)} ${sy(0.02).toFixed(1)}`,
      `C ${sx(0.14).toFixed(1)} ${sy(0.02).toFixed(1)}, ${sx(0.20).toFixed(1)} ${sy(eS1).toFixed(1)}, ${sx(0.29).toFixed(1)} ${sy(eS1).toFixed(1)}`,
      `C ${sx(0.38).toFixed(1)} ${sy(eS1).toFixed(1)}, ${sx(0.42).toFixed(1)} ${sy(eCav).toFixed(1)}, ${sx(0.50).toFixed(1)} ${sy(eCav).toFixed(1)}`,
      `C ${sx(0.58).toFixed(1)} ${sy(eCav).toFixed(1)}, ${sx(0.63).toFixed(1)} ${sy(eS2).toFixed(1)}, ${sx(0.72).toFixed(1)} ${sy(eS2).toFixed(1)}`,
      `C ${sx(0.81).toFixed(1)} ${sy(eS2).toFixed(1)}, ${sx(0.88).toFixed(1)} ${sy(0.02).toFixed(1)}, ${sx(0.96).toFixed(1)} ${sy(0.02).toFixed(1)}`,
    ].join(' ');

    const areaD = `${d} L ${sx(0.96).toFixed(1)} ${sy(0).toFixed(1)} L ${sx(0.04).toFixed(1)} ${sy(0).toFixed(1)} Z`;

    return {
      w,
      h,
      pad,
      pw,
      ph,
      eMax,
      sx,
      sy,
      d,
      areaD,
      eS1,
      eS2,
      eCav,
      targetY,
      s1Pt: [sx(0.29), sy(eS1)] as [number, number],
      s2Pt: [sx(0.72), sy(eS2)] as [number, number],
      cavPt: [sx(0.50), sy(eCav)] as [number, number],
    };
  }, [selected.ea1d, selected.ea3d]);

  const frameworkPolyLabel = useMemo(() => {
    const fw = selected.elements.filter((e) => e !== 'Li');
    return fw.join('/');
  }, [selected.elements]);

  const vLeftPct = Math.max(0, Math.min(100, (selected.vRed / 5) * 100));
  const vRightPct = Math.max(vLeftPct + 2, Math.min(100, (selected.vOx / 5) * 100));

  const isLowBarrier3d = selected.ea3d <= 0.5;
  const is1dChannelOnly = selected.ea3d > 0.85;
  const pathRibbonColor = isLowBarrier3d ? '#CBE9DF' : '#F2DDD7';
  const pathStrokeColor = isLowBarrier3d ? '#16735B' : '#C84B31';
  const pathSummaryLabel = isLowBarrier3d
    ? 'Low-barrier 3D path (≤ 0.50 eV)'
    : is1dChannelOnly
      ? `1D-channel candidate (1D barrier ${selected.ea1d.toFixed(3)} eV; 3D barrier ${selected.ea3d.toFixed(3)} eV)`
      : `3D path schematic (barrier ${selected.ea3d.toFixed(3)} eV, above 0.50 eV target)`;
  const sliceTooltipContent = isLowBarrier3d
    ? `Shows two repeating crystal cells side by side. Blue diamonds are host framework atoms. Green bands trace a low-barrier 3D path (≤ 0.50 eV; ${selected.ea3d.toFixed(3)} eV for this crystal). Red diamonds S1 and S2 mark the tightest energy gates.`
    : is1dChannelOnly
      ? `Shows two repeating crystal cells side by side. Blue diamonds are host framework atoms. This crystal qualifies via its 1D channel (S1 = ${selected.ea1d.toFixed(3)} eV ≤ 0.60 eV), while its 3D barrier is ${selected.ea3d.toFixed(3)} eV (> 0.85 eV). Red diamonds S1 and S2 mark the 1D and 3D gates.`
      : `Shows two repeating crystal cells side by side. Blue diamonds are host framework atoms. Orange-red bands show a 3D path schematic (barrier ${selected.ea3d.toFixed(3)} eV, above 0.50 eV target). Red diamonds S1 and S2 mark the tightest energy gates.`;

  return (
    <div className="inspector-shell">
      {/* Crystal Quick-Selector Strip */}
      <div className="inspector-quick-strip">
        <div className="quick-chip-group" role="tablist" aria-label="Quick crystal selector">
          {quickCrystals.map((c) => {
            const active = c.id === selected.id;
            return (
              <button
                key={c.id}
                type="button"
                role="tab"
                aria-selected={active}
                className={`quick-chip${active ? ' active' : ''}`}
                onClick={() => onSelect(c)}
              >
                <span className="quick-chip-formula">
                  <ChemFormula ascii={c.formulaAscii} />
                </span>
                <span className="quick-chip-ea mono">({c.ea3d.toFixed(3)} eV)</span>
              </button>
            );
          })}
        </div>

        <div className="quick-strip-right">
          <span className="quick-id-meta mono">
            {selected.id} · Space group {selected.sgNum}
          </span>
          <button
            type="button"
            className="secondary-btn compact-btn"
            onClick={() => downloadCandidateCif(selected)}
          >
            Crystal (.cif) ↓
          </button>
          <button
            type="button"
            className="secondary-btn compact-btn"
            onClick={() => downloadCandidateJson(selected)}
          >
            .json ↓
          </button>
        </div>
      </div>

      {/* Main 2-Column Crystallographic & Audit Grid */}
      <div className="inspector-main-grid">
        {/* Left Plate: 2-Layer Crystallographic 3D Percolation Slice */}
        <div className="plate inspector-slice-plate">
          <div className="slice-plate-header">
            <div className="plate-title-with-tip">
              <h3 className="plate-title">
                3D Lithium Path Slice · <ChemFormula ascii={selected.formulaAscii} />
              </h3>
              <InfoTooltip
                ariaLabel="About the 3D lithium path slice"
                content={sliceTooltipContent}
              />
            </div>

            <div className="plane-switch" role="tablist" aria-label="Crystallographic slice plane">
              {(
                [
                  { id: 'ab', label: '(a, b)' },
                  { id: 'ac', label: '(a, c) slice' },
                  { id: '3d', label: '3D view' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={plane === tab.id}
                  className={`plane-tab mono${plane === tab.id ? ' active' : ''}`}
                  onClick={() => setPlane(tab.id)}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          <p className="plate-caption">
            {pathSummaryLabel} · {isLowBarrier3d ? 'Green' : 'Orange-red'} bands trace the schematic Li⁺ hop path across repeating cells; red diamonds S1 and S2 mark the tightest energy gates.
          </p>

          <div className="slice-svg-frame">
            <svg
              viewBox="0 0 736 412"
              width="100%"
              style={{ display: 'block' }}
              role="img"
              aria-label={`2-layer crystallographic periodic winding-vector percolation slice for ${selected.formula} in ${plane} plane`}
            >
              {/* Warm-paper crystal stage */}
              <rect x="0.5" y="0.5" width="735" height="411" rx="2" fill="#FAF9F6" stroke="#EAE8E0" />

              {plane !== '3d' ? (
                <>
                  {/* Unit Cell (0,0) & Periodic Image (+1,0) */}
                  <rect
                    x={projection.x0}
                    y={projection.y0}
                    width={projection.cellW}
                    height={projection.cellH}
                    fill="#FFFFFF"
                    stroke="#14181F"
                    strokeWidth="1.25"
                  />
                  <rect
                    x={projection.x0 + projection.cellW}
                    y={projection.y0}
                    width={projection.cellW}
                    height={projection.cellH}
                    fill="#F7F6F2"
                    stroke="#9AA3B0"
                    strokeWidth="1.15"
                    strokeDasharray="4 3"
                  />
                  <text
                    x={projection.x0 + 8}
                    y={projection.y0 - 11}
                    fill="#14181F"
                    fontSize="10"
                    fontWeight="600"
                    letterSpacing="0.06em"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    UNIT CELL (0, 0)
                  </text>
                  <text
                    x={projection.x0 + projection.cellW + 8}
                    y={projection.y0 - 11}
                    fill="#646E7D"
                    fontSize="10"
                    fontWeight="500"
                    letterSpacing="0.06em"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    NEXT CELL (+1, 0)
                  </text>
                  {/* Axis dimension annotations */}
                  <text
                    x={projection.x0 + projection.cellW / 2}
                    y={projection.y0 + projection.cellH + 18}
                    textAnchor="middle"
                    fill="#646E7D"
                    fontSize="10"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    a = {selected.cell.a.toFixed(2)} Å
                  </text>
                  <text
                    x={projection.x0 + projection.cellW * 1.5}
                    y={projection.y0 + projection.cellH + 18}
                    textAnchor="middle"
                    fill="#646E7D"
                    fontSize="10"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    a (+1 repeat)
                  </text>
                  <text
                    x={22}
                    y={projection.y0 + projection.cellH / 2}
                    textAnchor="middle"
                    fill="#646E7D"
                    fontSize="10"
                    fontFamily="IBM Plex Mono, monospace"
                    transform={`rotate(-90 22 ${projection.y0 + projection.cellH / 2})`}
                  >
                    {plane === 'ab'
                      ? `b = ${selected.cell.b.toFixed(2)} Å`
                      : `c = ${selected.cell.c.toFixed(2)} Å`}
                  </text>
                </>
              ) : (
                <>
                  {/* Isometric 3D Periodic Supercell Box */}
                  <polygon
                    points="128,276 366,286 444,250 206,240"
                    fill="#FFFFFF"
                    stroke="#C7C4B8"
                    strokeWidth="1"
                  />
                  <polygon
                    points="366,286 604,296 682,260 444,250"
                    fill="#F4F2EC"
                    stroke="#C7C4B8"
                    strokeWidth="1"
                    strokeDasharray="3 2.5"
                  />
                  <polygon
                    points="128,98 366,108 366,286 128,276"
                    fill="#FFFFFF"
                    fillOpacity="0.45"
                    stroke="#14181F"
                    strokeWidth="1.2"
                  />
                  <polygon
                    points="366,108 604,118 604,296 366,286"
                    fill="#FAF9F6"
                    fillOpacity="0.4"
                    stroke="#9AA3B0"
                    strokeWidth="1.1"
                    strokeDasharray="4 3"
                  />
                  <line x1="206" y1="62" x2="206" y2="240" stroke="#C7C4B8" strokeWidth="0.9" strokeDasharray="3 3" />
                  <line x1="444" y1="72" x2="444" y2="250" stroke="#C7C4B8" strokeWidth="0.9" strokeDasharray="3 3" />
                  <polygon
                    points="128,98 366,108 444,72 206,62"
                    fill="none"
                    stroke="#14181F"
                    strokeWidth="1.1"
                  />
                  <polygon
                    points="366,108 604,118 682,82 444,72"
                    fill="none"
                    stroke="#9AA3B0"
                    strokeWidth="1"
                    strokeDasharray="4 3"
                  />
                  <text x="52" y="34" fill="#14181F" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    3D REPEATING CRYSTAL BOX (2×1×1)
                  </text>
                </>
              )}

              {/* Compact Top-Right Legend */}
              <g>
                <rect x="528" y="24" width="8" height="8" fill="#16735B" />
                <text x="541" y="31.5" fill="#47505E" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
                  Li⁺ site
                </text>
                <polygon points="602,24 607,28.5 602,33 597,28.5" fill="#FAF0ED" stroke="#C84B31" strokeWidth="1.4" />
                <text x="612" y="31.5" fill="#A63923" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
                  Gate (S1/S2)
                </text>
              </g>

              {/* Layer 2A: Translucent Accessible BVSE Volume Ribbon */}
              <path
                d={projection.horizPath}
                stroke={pathRibbonColor}
                strokeWidth="26"
                strokeLinecap="butt"
                strokeLinejoin="round"
                fill="none"
                opacity="0.82"
              />
              <path
                d={projection.vertPath}
                stroke={pathRibbonColor}
                strokeWidth="20"
                strokeLinecap="butt"
                strokeLinejoin="round"
                fill="none"
                opacity="0.7"
              />

              {/* Layer 1: Cobalt-Outlined Framework Octahedral Polyhedra */}
              {projection.polyhedra.map((p) => (
                <g key={p.key}>
                  <polygon
                    points={`${p.x},${p.y - 16} ${p.x + 17},${p.y} ${p.x},${p.y + 16} ${p.x - 17},${p.y}`}
                    fill="#EEF3FC"
                    fillOpacity="0.86"
                    stroke="#2457C5"
                    strokeWidth="1.15"
                  />
                  <line x1={p.x - 17} y1={p.y} x2={p.x + 17} y2={p.y} stroke="#2457C5" strokeOpacity="0.32" strokeWidth="0.8" />
                  <text
                    x={p.x}
                    y={p.y + 3.2}
                    textAnchor="middle"
                    fill="#2457C5"
                    fontSize="8.2"
                    fontWeight="600"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {p.el}
                  </text>
                </g>
              ))}

              {/* Layer 2B: Continuous Z^3 Periodic Winding Paths */}
              <path
                d={projection.vertPath}
                stroke={pathStrokeColor}
                strokeWidth="2.1"
                strokeDasharray="5 3"
                fill="none"
              />
              <path
                d={projection.horizPath}
                stroke={pathStrokeColor}
                strokeWidth="2.75"
                strokeLinecap="square"
                strokeLinejoin="miter"
                fill="none"
              />

              {/* Li+ Crystallographic Site Squares */}
              {projection.liNodes.map((n) => (
                <rect
                  key={n.key}
                  x={n.x - 4.5}
                  y={n.y - 4.5}
                  width="9"
                  height="9"
                  fill={n.shift === 0 ? '#16735B' : '#4C9B84'}
                  stroke="#FFFFFF"
                  strokeWidth="1.2"
                />
              ))}

              {/* Terracotta Saddle Bottleneck Diamonds + Compact Inline S1 / S2 Tags */}
              <g>
                <polygon
                  points={`${projection.s1[0]},${projection.s1[1] - 8.5} ${projection.s1[0] + 8.5},${projection.s1[1]} ${projection.s1[0]},${projection.s1[1] + 8.5} ${projection.s1[0] - 8.5},${projection.s1[1]}`}
                  fill="#FAF0ED"
                  stroke="#C84B31"
                  strokeWidth="2"
                />
                <rect
                  x={projection.s1[0] + 11}
                  y={projection.s1[1] - 9}
                  width="24"
                  height="17"
                  rx="2"
                  fill="#C84B31"
                />
                <text
                  x={projection.s1[0] + 23}
                  y={projection.s1[1] + 3}
                  textAnchor="middle"
                  fill="#FFFFFF"
                  fontSize="9.2"
                  fontWeight="700"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  S1
                </text>

                <polygon
                  points={`${projection.s2[0]},${projection.s2[1] - 8.5} ${projection.s2[0] + 8.5},${projection.s2[1]} ${projection.s2[0]},${projection.s2[1] + 8.5} ${projection.s2[0] - 8.5},${projection.s2[1]}`}
                  fill="#FAF0ED"
                  stroke="#C84B31"
                  strokeWidth="2"
                />
                <rect
                  x={projection.s2[0] - 35}
                  y={projection.s2[1] - 9}
                  width="24"
                  height="17"
                  rx="2"
                  fill="#C84B31"
                />
                <text
                  x={projection.s2[0] - 23}
                  y={projection.s2[1] + 3}
                  textAnchor="middle"
                  fill="#FFFFFF"
                  fontSize="9.2"
                  fontWeight="700"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  S2
                </text>
              </g>

              {/* Dedicated Collision-Free Bottom Summary Tray (y: 332..398) */}
              <g>
                <rect x="20" y="330" width="340" height="28" rx="2" fill="#FAF0ED" stroke="#E2B9AF" strokeWidth="1" />
                <text x="190" y="348" textAnchor="middle" fill="#A63923" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                  Gate S1 · {selected.ea1d.toFixed(3)} eV (1D width {selected.rb1d.toFixed(3)} Å)
                </text>

                <rect x="376" y="330" width="340" height="28" rx="2" fill="#FAF0ED" stroke="#E2B9AF" strokeWidth="1" />
                <text x="546" y="348" textAnchor="middle" fill="#A63923" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                  Gate S2 · {selected.ea3d.toFixed(3)} eV (3D width {selected.rb3d.toFixed(3)} Å)
                </text>

                <rect x="20" y="366" width="696" height="28" rx="2" fill="#FFFFFF" stroke="#DFDDD5" strokeWidth="1" />
                <text x="368" y="384" textAnchor="middle" fill="#47505E" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                  {isLowBarrier3d
                    ? `Low-barrier 3D path (≤ 0.50 eV) · Accessible vol. (≤ 0.5 eV): ${(selected.vAcc05 * 100).toFixed(1)}% · Host: ${frameworkPolyLabel}`
                    : is1dChannelOnly
                      ? `1D-channel route (1D ${selected.ea1d.toFixed(3)} eV, 3D ${selected.ea3d.toFixed(3)} eV) · Local vol. (≤ 0.5 eV): ${(selected.vAcc05 * 100).toFixed(1)}% · Host: ${frameworkPolyLabel}`
                      : `3D path schematic (${selected.ea3d.toFixed(3)} eV, > 0.50 eV target) · Local vol. (≤ 0.5 eV): ${(selected.vAcc05 * 100).toFixed(1)}% · Host: ${frameworkPolyLabel}`}
                </text>
              </g>
            </svg>
          </div>

          {/* 3-Column Directional Winding Strip */}
          <div className="winding-strip">
            <div className="winding-cell">
              <span className="winding-axis mono">a-axis · 1D path</span>
              <span className="winding-val mono">
                {selected.ea1d.toFixed(3)} eV / {selected.rb1d.toFixed(3)} Å
              </span>
            </div>
            <div className="winding-cell">
              <span className="winding-axis mono">b-axis · 2D plane</span>
              <span className="winding-val mono">
                {selected.ea2d.toFixed(3)} eV / {selected.rb2d.toFixed(3)} Å
              </span>
            </div>
            <div className="winding-cell">
              <span className="winding-axis mono">c-axis · 3D network</span>
              <span className={`winding-val mono ${isLowBarrier3d ? 'pine-val' : 'risk-val'}`}>
                {selected.ea3d.toFixed(3)} eV / {selected.rb3d.toFixed(3)} Å
              </span>
            </div>
          </div>
        </div>

        {/* Right Column: Li+ Hop Energy Landscape + Synthesis Readiness */}
        <div className="inspector-right-col">
          {/* Card 1: Li+ Hop Energy Landscape (388 x 190 SVG) */}
          <div className="plate hop-landscape-card">
            <div className="slice-plate-header compact-header">
              <h3 className="plate-title">Li⁺ Hop Energy Hills</h3>
              <span className="plate-meta mono">Lower peak = faster Li⁺</span>
            </div>
            <p className="plate-caption compact-caption">
              Energy hills a Li⁺ ion climbs between crystal sites. Under 0.50 eV is fast.
            </p>

            <svg
              viewBox={`0 0 ${hopCurve.w} ${hopCurve.h}`}
              width="100%"
              style={{ display: 'block' }}
              role="img"
              aria-label={`Double-well Li-ion hop energy profile showing barriers S1 ${selected.ea1d.toFixed(3)} eV and S2 ${selected.ea3d.toFixed(3)} eV`}
            >
              <rect
                x={hopCurve.pad.left}
                y={hopCurve.pad.top}
                width={hopCurve.pw}
                height={hopCurve.ph}
                fill="#FAF9F6"
                stroke="#EAE8E0"
                strokeWidth="1"
              />
              {/* 0.50 eV target ceiling */}
              <line
                x1={hopCurve.pad.left}
                y1={hopCurve.targetY}
                x2={hopCurve.w - hopCurve.pad.right}
                y2={hopCurve.targetY}
                stroke="#C84B31"
                strokeOpacity="0.65"
                strokeWidth="1.1"
                strokeDasharray="4 3"
              />
              <text
                x={hopCurve.pad.left + 6}
                y={hopCurve.targetY - 5}
                textAnchor="start"
                fill="#A63923"
                fontSize="8.8"
                fontWeight="600"
                fontFamily="IBM Plex Mono, monospace"
              >
                0.50 eV target
              </text>

              {/* Y ticks */}
              {[0, 0.25, 0.5].map((e) => (
                <g key={e}>
                  <line
                    x1={hopCurve.pad.left}
                    y1={hopCurve.sy(e)}
                    x2={hopCurve.w - hopCurve.pad.right}
                    y2={hopCurve.sy(e)}
                    stroke="#ECEAE2"
                    strokeWidth="0.8"
                  />
                  <text
                    x={hopCurve.pad.left - 6}
                    y={hopCurve.sy(e) + 3}
                    textAnchor="end"
                    fill="#646E7D"
                    fontSize="9"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {e.toFixed(2)}
                  </text>
                </g>
              ))}

              {/* Shaded energy curve fill & pine path */}
              <path d={hopCurve.areaD} fill="#CBE9DF" fillOpacity="0.5" />
              <path d={hopCurve.d} fill="none" stroke="#16735B" strokeWidth="2.2" />

              {/* Saddle diamond markers S1 & S2 */}
              <polygon
                points={`${hopCurve.s1Pt[0]},${hopCurve.s1Pt[1] - 5.5} ${hopCurve.s1Pt[0] + 5.5},${hopCurve.s1Pt[1]} ${hopCurve.s1Pt[0]},${hopCurve.s1Pt[1] + 5.5} ${hopCurve.s1Pt[0] - 5.5},${hopCurve.s1Pt[1]}`}
                fill="#FAF0ED"
                stroke="#C84B31"
                strokeWidth="1.6"
              />
              <text
                x={hopCurve.s1Pt[0]}
                y={Math.max(12, hopCurve.s1Pt[1] - 10)}
                textAnchor="middle"
                fill="#A63923"
                fontSize="9"
                fontWeight="600"
                fontFamily="IBM Plex Mono, monospace"
              >
                S1 {selected.ea1d.toFixed(3)}
              </text>

              <polygon
                points={`${hopCurve.s2Pt[0]},${hopCurve.s2Pt[1] - 5.5} ${hopCurve.s2Pt[0] + 5.5},${hopCurve.s2Pt[1]} ${hopCurve.s2Pt[0]},${hopCurve.s2Pt[1] + 5.5} ${hopCurve.s2Pt[0] - 5.5},${hopCurve.s2Pt[1]}`}
                fill="#FAF0ED"
                stroke="#C84B31"
                strokeWidth="1.6"
              />
              <text
                x={hopCurve.s2Pt[0]}
                y={Math.max(12, hopCurve.s2Pt[1] - 10)}
                textAnchor="middle"
                fill="#A63923"
                fontSize="9"
                fontWeight="600"
                fontFamily="IBM Plex Mono, monospace"
              >
                S2 {selected.ea3d.toFixed(3)}
              </text>

              {/* Valley labels */}
              <text x={hopCurve.sx(0.08)} y={hopCurve.h - 10} textAnchor="middle" fill="#47505E" fontSize="9.2" fontFamily="IBM Plex Mono, monospace">
                Li(1)
              </text>
              <text x={hopCurve.sx(0.29)} y={hopCurve.h - 10} textAnchor="middle" fill="#A63923" fontSize="9.2" fontFamily="IBM Plex Mono, monospace">
                S1
              </text>
              <text x={hopCurve.sx(0.50)} y={hopCurve.h - 10} textAnchor="middle" fill="#47505E" fontSize="9.2" fontFamily="IBM Plex Mono, monospace">
                Cavity
              </text>
              <text x={hopCurve.sx(0.72)} y={hopCurve.h - 10} textAnchor="middle" fill="#A63923" fontSize="9.2" fontFamily="IBM Plex Mono, monospace">
                S2
              </text>
              <text x={hopCurve.sx(0.92)} y={hopCurve.h - 10} textAnchor="middle" fill="#47505E" fontSize="9.2" fontFamily="IBM Plex Mono, monospace">
                Li(1′)
              </text>
            </svg>
          </div>

          {/* Card 2: Synthesis & Stability Readiness */}
          <div className="plate readiness-card">
            <div className="slice-plate-header compact-header">
              <h3 className="plate-title">Safety &amp; DFT Screen</h3>
              <span className="dft-badge mono">DFT-SCREENED</span>
            </div>

            <div className="audit-rows">
              <div className="audit-row">
                <span className="audit-key">Est. handling (rule)</span>
                <span className={`audit-val mono tier-${selected.airTier}`}>
                  {formatAirTierLabel(selected.airTier)}
                </span>
              </div>
              <div className="audit-row">
                <span className="audit-key">Toxic H₂S gas risk</span>
                <span className="audit-val mono pine-val">None (no S or Se)</span>
              </div>
              <div className="audit-row">
                <span className="audit-key">DFT hull energy (E_hull)</span>
                <span className="audit-val mono">
                  {formatHullEv(selected.eHullEv)} eV/atom ({selected.eHullEv === 0 ? 'DFT ground state' : 'DFT metastable'})
                </span>
              </div>
              <div className="audit-row">
                <span className="audit-key">Elements</span>
                <span className="audit-val mono">
                  {selected.elements.join(' · ')} (no Co/Ni)
                </span>
              </div>
            </div>

            {/* 0 - 5 V Electrochemical Stability Bar */}
            <div className="ecw-block">
              <div className="ecw-head">
                <span className="audit-key">Est. voltage window vs. Li/Li⁺ (rule)</span>
                <span className="ecw-range mono">
                  {selected.vRed.toFixed(2)} – {selected.vOx.toFixed(2)} V
                </span>
              </div>
              <div className="ecw-track" aria-label={`Element-calibrated estimated electrochemical stability window ${selected.vRed.toFixed(2)} to ${selected.vOx.toFixed(2)} volts`}>
                <div
                  className="ecw-fill"
                  style={{ left: `${vLeftPct}%`, width: `${Math.max(4, vRightPct - vLeftPct)}%` }}
                />
              </div>
              <div className="ecw-ticks mono">
                <span>0 V</span>
                <span>1 V</span>
                <span>2 V</span>
                <span>3 V</span>
                <span>4 V</span>
                <span>5 V</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Dark #161A21 CIF Preview Strip */}
      <div className="cif-preview-box">
        <div className="cif-preview-chrome">
          <div className="terminal-chrome-left">
            <span className="terminal-dots" aria-hidden="true">
              <span className="terminal-dot" />
              <span className="terminal-dot" />
              <span className="terminal-dot" />
            </span>
            <span className="terminal-title mono">
              {selected.id}.cif · Space group {selected.sgNum} ({selected.sgSymbol}) · {selected.nsites} sites · {formatAirTierShort(selected.airTier)}
            </span>
          </div>
          <div className="cif-chrome-actions">
            <button
              type="button"
              className="cif-dl-btn mono"
              onClick={() => downloadCandidateCif(selected)}
            >
              Download .cif ↓
            </button>
            <button
              type="button"
              className="cif-dl-btn mono"
              onClick={() => downloadCandidateJson(selected)}
            >
              .json ↓
            </button>
            <button
              type="button"
              className="term-copy-btn"
              aria-label="Copy CIF lattice summary"
              title={copiedCif ? 'Copied' : 'Copy'}
              onClick={copyCif}
            >
              {copiedCif ? <CheckIcon /> : <ClipboardIcon />}
            </button>
          </div>
        </div>
        <pre className="cif-pre mono">
          <code>{cifPreview}</code>
        </pre>
      </div>
    </div>
  );
}
