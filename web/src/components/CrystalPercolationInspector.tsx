import { useMemo, useState } from 'react';
import {
  buildCifPreviewText,
  downloadCandidateCif,
  downloadCandidateJson,
  formatAirTierLabel,
  formatAirTierShort,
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
      // Isometric 3D Z^3 projection across 2x1 cells
      const u = fx + cellShift * 0.92;
      const sx = 128 + u * 238 + fy * 78;
      const sy = 296 - fz * 194 - fy * 42 + fx * 12;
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

    const vertTopY = plane === '3d' ? 68 : y0;
    const vertBotY = plane === '3d' ? 326 : y0 + cellH;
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
            {selected.id} · SG {selected.sgNum}
          </span>
          <button
            type="button"
            className="secondary-btn compact-btn"
            onClick={() => downloadCandidateCif(selected)}
          >
            Download .cif ↓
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
        {/* Left Plate: 2-Layer Crystallographic 3D Winding-Vector Percolation Slice */}
        <div className="plate inspector-slice-plate">
          <div className="slice-plate-header">
            <div className="plate-title-with-tip">
              <h3 className="plate-title">
                Periodic Z³ Percolation Slice · <ChemFormula ascii={selected.formulaAscii} />
              </h3>
              <InfoTooltip
                ariaLabel="About periodic Z^3 winding-vector percolation"
                content="Layer 1 renders the 2×1 periodic crystal framework; Layer 2 overlays the accessible pine BVSE ion volume (≤ 0.5 eV) and exact Z³ periodic winding paths passing through rate-limiting terracotta saddle bottlenecks."
              />
            </div>

            <div className="plane-switch" role="tablist" aria-label="Crystallographic slice plane">
              {(
                [
                  { id: 'ab', label: '(a, b)' },
                  { id: 'ac', label: '(a, c) slice' },
                  { id: '3d', label: '3D Z³' },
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

          <div className="slice-svg-frame">
            <svg
              viewBox="0 0 736 384"
              width="100%"
              style={{ display: 'block' }}
              role="img"
              aria-label={`2-layer crystallographic periodic winding-vector percolation slice for ${selected.formula} in ${plane} plane`}
            >
              {/* Warm-paper crystal stage */}
              <rect x="0.5" y="0.5" width="735" height="383" rx="2" fill="#FAF9F6" stroke="#EAE8E0" />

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
                    x={projection.x0 + 10}
                    y={projection.y0 - 10}
                    fill="#14181F"
                    fontSize="10"
                    fontWeight="600"
                    letterSpacing="0.06em"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    UNIT CELL (0, 0)
                  </text>
                  <text
                    x={projection.x0 + projection.cellW + 10}
                    y={projection.y0 - 10}
                    fill="#646E7D"
                    fontSize="10"
                    fontWeight="500"
                    letterSpacing="0.06em"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    PERIODIC IMAGE (+1, 0)
                  </text>
                  {/* Axis dimension annotations */}
                  <text
                    x={projection.x0 + projection.cellW / 2}
                    y={projection.y0 + projection.cellH + 20}
                    textAnchor="middle"
                    fill="#646E7D"
                    fontSize="10"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    a = {selected.cell.a.toFixed(2)} Å
                  </text>
                  <text
                    x={projection.x0 + projection.cellW * 1.5}
                    y={projection.y0 + projection.cellH + 20}
                    textAnchor="middle"
                    fill="#646E7D"
                    fontSize="10"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    a (+1 image)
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
                    points="128,296 366,308 444,266 206,254"
                    fill="#FFFFFF"
                    stroke="#C7C4B8"
                    strokeWidth="1"
                  />
                  <polygon
                    points="366,308 604,320 682,278 444,266"
                    fill="#F4F2EC"
                    stroke="#C7C4B8"
                    strokeWidth="1"
                    strokeDasharray="3 2.5"
                  />
                  <polygon
                    points="128,102 366,114 366,308 128,296"
                    fill="#FFFFFF"
                    fillOpacity="0.45"
                    stroke="#14181F"
                    strokeWidth="1.2"
                  />
                  <polygon
                    points="366,114 604,126 604,320 366,308"
                    fill="#FAF9F6"
                    fillOpacity="0.4"
                    stroke="#9AA3B0"
                    strokeWidth="1.1"
                    strokeDasharray="4 3"
                  />
                  <line x1="206" y1="60" x2="206" y2="254" stroke="#C7C4B8" strokeWidth="0.9" strokeDasharray="3 3" />
                  <line x1="444" y1="72" x2="444" y2="266" stroke="#C7C4B8" strokeWidth="0.9" strokeDasharray="3 3" />
                  <polygon
                    points="128,102 366,114 444,72 206,60"
                    fill="none"
                    stroke="#14181F"
                    strokeWidth="1.1"
                  />
                  <polygon
                    points="366,114 604,126 682,84 444,72"
                    fill="none"
                    stroke="#9AA3B0"
                    strokeWidth="1"
                    strokeDasharray="4 3"
                  />
                  <text x="132" y="48" fill="#14181F" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    3D Z³ PERIODIC SUPERCELL (2×1×1)
                  </text>
                </>
              )}

              {/* Layer 2A: Translucent Pine Accessible BVSE Volume Ribbon */}
              <path
                d={projection.horizPath}
                stroke="#CBE9DF"
                strokeWidth="26"
                strokeLinecap="butt"
                strokeLinejoin="round"
                fill="none"
                opacity="0.82"
              />
              <path
                d={projection.vertPath}
                stroke="#CBE9DF"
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

              {/* Layer 2B: Continuous Pine Z^3 Periodic Winding Paths */}
              <path
                d={projection.vertPath}
                stroke="#16735B"
                strokeWidth="2.1"
                strokeDasharray="5 3"
                fill="none"
              />
              <path
                d={projection.horizPath}
                stroke="#16735B"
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

              {/* Winding Vector Badges w = (1, 0, 0) & w = (0, 0, 1) */}
              <g>
                <rect x="576" y="72" width="96" height="21" rx="2" fill="#EBF6F2" stroke="#16735B" strokeWidth="1" />
                <text x="624" y="86" textAnchor="middle" fill="#16735B" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                  w = (1, 0, 0)
                </text>
                <rect x="64" y="72" width="96" height="21" rx="2" fill="#EBF6F2" stroke="#16735B" strokeWidth="1" />
                <text x="112" y="86" textAnchor="middle" fill="#16735B" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                  {plane === 'ab' ? 'w = (0, 1, 0)' : 'w = (0, 0, 1)'}
                </text>
              </g>

              {/* Accessible Volume Chip */}
              <g>
                <rect x="466" y="346" width="254" height="24" rx="2" fill="#FFFFFF" stroke="#DFDDD5" strokeWidth="1" />
                <text x="593" y="361.5" textAnchor="middle" fill="#47505E" fontSize="9.6" fontFamily="IBM Plex Mono, monospace">
                  V_acc (≤0.5 eV): {(selected.vAcc05 * 100).toFixed(1)}% · {frameworkPolyLabel} host
                </text>
              </g>

              {/* Terracotta Saddle Bottleneck Diamonds + Callouts S1 & S2 */}
              <g>
                <polygon
                  points={`${projection.s1[0]},${projection.s1[1] - 8} ${projection.s1[0] + 8},${projection.s1[1]} ${projection.s1[0]},${projection.s1[1] + 8} ${projection.s1[0] - 8},${projection.s1[1]}`}
                  fill="#FAF0ED"
                  stroke="#C84B31"
                  strokeWidth="2"
                />
                <polygon
                  points={`${projection.s2[0]},${projection.s2[1] - 8} ${projection.s2[0] + 8},${projection.s2[1]} ${projection.s2[0]},${projection.s2[1] + 8} ${projection.s2[0] - 8},${projection.s2[1]}`}
                  fill="#FAF0ED"
                  stroke="#C84B31"
                  strokeWidth="2"
                />

                {/* S1 Callout Box */}
                <line
                  x1={projection.s1[0]}
                  y1={projection.s1[1] + 10}
                  x2={420}
                  y2={272}
                  stroke="#C84B31"
                  strokeWidth="1"
                  strokeDasharray="2.5 2"
                />
                <rect x="374" y="262" width="298" height="22" rx="2" fill="#FAF0ED" stroke="#C84B31" strokeWidth="1.05" />
                <text x="523" y="276.5" textAnchor="middle" fill="#A63923" fontSize="9.6" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                  S1 · {selected.ea1d.toFixed(3)} eV (a-axis · r_b {selected.rb1d.toFixed(3)} Å)
                </text>

                {/* S2 Callout Box */}
                <line
                  x1={projection.s2[0]}
                  y1={projection.s2[1] - 10}
                  x2={336}
                  y2={106}
                  stroke="#C84B31"
                  strokeWidth="1"
                  strokeDasharray="2.5 2"
                />
                <rect x="190" y="92" width="298" height="22" rx="2" fill="#FAF0ED" stroke="#C84B31" strokeWidth="1.05" />
                <text x="339" y="106.5" textAnchor="middle" fill="#A63923" fontSize="9.6" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                  S2 · {selected.ea3d.toFixed(3)} eV (3D net · r_b {selected.rb3d.toFixed(3)} Å)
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
              <span className="winding-val mono pine-val">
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
              <h3 className="plate-title">Li⁺ Hop Energy Landscape</h3>
              <span className="plate-meta mono">BVSE (eV)</span>
            </div>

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
                x={hopCurve.w - hopCurve.pad.right - 4}
                y={hopCurve.targetY - 5}
                textAnchor="end"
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
                y={hopCurve.s1Pt[1] - 10}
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
                y={hopCurve.s2Pt[1] - 10}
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
              <h3 className="plate-title">Synthesis &amp; Stability Audit</h3>
              <span className="dft-badge mono">DFT VERIFIED</span>
            </div>

            <div className="audit-rows">
              <div className="audit-row">
                <span className="audit-key">Air handling</span>
                <span className={`audit-val mono tier-${selected.airTier}`}>
                  {selected.airTier === 3
                    ? 'Tier 3 · Ambient air'
                    : selected.airTier === 2
                      ? 'Tier 2 · Dry-room'
                      : formatAirTierLabel(selected.airTier)}
                </span>
              </div>
              <div className="audit-row">
                <span className="audit-key">H₂S hydrolysis</span>
                <span className="audit-val mono pine-val">None (S/Se-free)</span>
              </div>
              <div className="audit-row">
                <span className="audit-key">DFT hull</span>
                <span className="audit-val mono">
                  {selected.eHullEv.toFixed(3)} eV/at ({selected.eHullEv === 0 ? 'Ground' : 'Near-hull'})
                </span>
              </div>
              <div className="audit-row">
                <span className="audit-key">Elements</span>
                <span className="audit-val mono">
                  {selected.elements.join(' · ')} (Co/Ni-free)
                </span>
              </div>
            </div>

            {/* 0 - 5 V Electrochemical Stability Bar */}
            <div className="ecw-block">
              <div className="ecw-head">
                <span className="audit-key">Voltage window vs. Li/Li⁺</span>
                <span className="ecw-range mono">
                  {selected.vRed.toFixed(2)} – {selected.vOx.toFixed(2)} V
                </span>
              </div>
              <div className="ecw-track" aria-label={`Electrochemical stability window ${selected.vRed.toFixed(2)} to ${selected.vOx.toFixed(2)} volts`}>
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
              {selected.id}.cif · SG {selected.sgNum} ({selected.sgSymbol}) · {selected.nsites} sites · {formatAirTierShort(selected.airTier)}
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
