import { useMemo, useState } from 'react';
import rawCandidates from '../data/candidates305.json';
import {
  buildFilteredCsv,
  DEFAULT_CANDIDATE_ID,
  downloadCandidateCif,
  formatAirTierLabel,
  formatBarrierVerdict,
  formatClassLabel,
  formatGapVerdict,
  formatHullEv,
  triggerDownload,
  type Candidate,
  type ChemFilter,
  type SortDir,
  type SortField,
} from '../data/types.ts';
import { AtlasScatterPlot } from './AtlasScatterPlot.tsx';
import { ChemFormula } from './ChemFormula.tsx';
import { CrystalPercolationInspector } from './CrystalPercolationInspector.tsx';
import { SearchIcon } from './Icons.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';

const ALL_CANDIDATES = rawCandidates as unknown as Candidate[];

type WorkbenchMode = 'atlas' | 'inspector';

export function ElectrolyteWorkbench() {
  const [mode, setMode] = useState<WorkbenchMode>('atlas');
  const [chemFilter, setChemFilter] = useState<ChemFilter>('all');
  const [maxBarrier, setMaxBarrier] = useState<number>(0.5);
  const [minBandGap, setMinBandGap] = useState<number>(3.0);
  const [earthAbundantOnly, setEarthAbundantOnly] = useState<boolean>(true);
  const [query, setQuery] = useState<string>('');
  const [sortField, setSortField] = useState<SortField>('featured');
  const [sortDir, setSortDir] = useState<SortDir>('asc');
  const [page, setPage] = useState<number>(1);
  const [pageSize, setPageSize] = useState<number>(7);
  const [selectedId, setSelectedId] = useState<string>(DEFAULT_CANDIDATE_ID);

  const selected = useMemo(
    () => ALL_CANDIDATES.find((c) => c.id === selectedId) ?? ALL_CANDIDATES[0],
    [selectedId]
  );

  const filteredCandidates = useMemo(() => {
    const q = query.trim().toLowerCase();
    const barrierUnbounded = maxBarrier >= 0.89;
    return ALL_CANDIDATES.filter((c) => {
      if (chemFilter !== 'all' && c.chemClass !== chemFilter) return false;
      if (!barrierUnbounded && c.ea3d > maxBarrier + 1e-9) return false;
      if (c.bandGapEv < minBandGap - 1e-9) return false;
      if (earthAbundantOnly && !c.earthAbundant) return false;
      if (q) {
        const hay = `${c.formula} ${c.formulaAscii} ${c.rawFormula} ${c.id} ${c.chemsys} ${c.chemClass}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [chemFilter, maxBarrier, minBandGap, earthAbundantOnly, query]);

  const filteredIds = useMemo(() => new Set(filteredCandidates.map((c) => c.id)), [filteredCandidates]);

  const sortedCandidates = useMemo(() => {
    const arr = [...filteredCandidates];
    const dir = sortDir === 'asc' ? 1 : -1;
    arr.sort((a, b) => {
      if (sortField === 'featured') {
        if (a.featuredRank !== b.featuredRank) return a.featuredRank - b.featuredRank;
        return a.ea3d - b.ea3d;
      }
      if (sortField === 'formula') return a.formulaAscii.localeCompare(b.formulaAscii) * dir;
      if (sortField === 'chemClass') return a.chemClass.localeCompare(b.chemClass) * dir;
      if (sortField === 'ea3d') return (a.ea3d - b.ea3d) * dir;
      if (sortField === 'rb3d') return (a.rb3d - b.rb3d) * dir;
      if (sortField === 'eHullEv') return (a.eHullEv - b.eHullEv) * dir;
      if (sortField === 'bandGapEv') return (a.bandGapEv - b.bandGapEv) * dir;
      if (sortField === 'airTier') return (a.airTier - b.airTier) * dir;
      return 0;
    });
    return arr;
  }, [filteredCandidates, sortField, sortDir]);

  const totalPages = Math.max(1, Math.ceil(sortedCandidates.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const visibleRows = useMemo(() => {
    const start = (safePage - 1) * pageSize;
    return sortedCandidates.slice(start, start + pageSize);
  }, [sortedCandidates, safePage, pageSize]);

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortField(field);
      setSortDir(field === 'bandGapEv' || field === 'rb3d' || field === 'airTier' ? 'desc' : 'asc');
    }
    setPage(1);
  };

  const resetAllFilters = () => {
    setChemFilter('all');
    setMaxBarrier(0.9);
    setMinBandGap(2.0);
    setEarthAbundantOnly(false);
    setQuery('');
    setSortField('featured');
    setSortDir('asc');
    setPage(1);
  };

  const isNarrowed =
    chemFilter !== 'all' || maxBarrier < 0.89 || minBandGap > 2.01 || earthAbundantOnly || query.trim() !== '';

  const barrierInfo = formatBarrierVerdict(selected.ea3d);
  const gapInfo = formatGapVerdict(selected.bandGapEv);
  const barrierBarPct = Math.max(6, Math.min(100, (1 - Math.min(selected.ea3d, 0.85) / 0.85) * 100));
  const gapBarPct = Math.max(10, Math.min(100, (Math.min(selected.bandGapEv, 6.5) / 6.5) * 100));

  const sortIndicator = (field: SortField) => {
    if (sortField !== field) return '';
    return sortDir === 'asc' ? ' ↑' : ' ↓';
  };

  return (
    <section id="candidates" className="workbench-section">
      <div className="container">
        <div className="workbench-top-row">
          <div className="heading-with-tip">
            <h2 className="section-title">Explore 305 non-sulfide candidates</h2>
            <InfoTooltip
              ariaLabel="About the 305 computationally screened non-sulfide candidate dataset"
              content="305 unique computationally screened, H₂S-free DFT crystals (all 305 retained from Alexandria PBE out of 534 screened across 502 Alexandria PBE and 32 Materials Project crystals; all absent from the OBELiX lab benchmark). Each passes DFT screening cutoffs: calculated hull energy E_hull ≤ 0.05 eV/atom (51 on the hull, 254 metastable) and calculated band gap ≥ 2.0 eV (model screens, not lab proof of stability or electron blocking). All 305 have low-barrier 3D or 1D lithium paths: 231 are 3D-connected (Eₐ,3D ≤ 0.85 eV), and 74 use 1D channels (Eₐ,1D ≤ 0.60 eV, Eₐ,3D > 0.85 eV). Moisture rules (estimates, not lab tests) group them into 124 estimated ambient-air, 95 estimated dry-room, and 86 estimated inert crystals."
            />
          </div>

          <div className="mode-switch" role="tablist" aria-label="Workbench view mode">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'atlas'}
              className={`mode-tab${mode === 'atlas' ? ' active' : ''}`}
              onClick={() => setMode('atlas')}
            >
              Candidate Atlas (305)
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'inspector'}
              className={`mode-tab${mode === 'inspector' ? ' active' : ''}`}
              onClick={() => setMode('inspector')}
            >
              3D Path Inspector
            </button>
          </div>
        </div>
        <p className="section-intro">
          All 305 H₂S-free non-sulfide candidates have low-barrier 3D or 1D lithium paths (231 3D-connected on this plot + 74 1D-channel in the table). Click any crystal to check its barriers, DFT band gap, and estimated handling tier.
        </p>

        {mode === 'atlas' ? (
          <>
            {/* Single-Row Filter Bar */}
            <div className="filter-bar">
              <div className="filter-group filter-chem-group">
                <span className="filter-label mono">CHEMISTRY</span>
                <div className="chem-tabs" role="tablist" aria-label="Filter by anion chemistry">
                  {(
                    [
                      { id: 'all', label: 'All' },
                      { id: 'oxide', label: 'Oxides' },
                      { id: 'halide', label: 'Halides' },
                      { id: 'oxyhalide', label: 'Oxyhalides' },
                    ] as const
                  ).map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      role="tab"
                      aria-selected={chemFilter === item.id}
                      className={`chem-tab${chemFilter === item.id ? ' active' : ''}`}
                      onClick={() => {
                        setChemFilter(item.id);
                        setPage(1);
                      }}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="filter-group filter-slider-group">
                <div className="slider-head">
                  <label htmlFor="slider-ea" className="filter-label-plain">
                    Max Barrier Eₐ
                  </label>
                  <span className="slider-val mono pine-val">
                    {maxBarrier >= 0.89 ? 'All' : `≤ ${maxBarrier.toFixed(2)} eV`}
                  </span>
                </div>
                <input
                  id="slider-ea"
                  type="range"
                  className="sq-slider pine-slider"
                  min={0.2}
                  max={0.9}
                  step={0.05}
                  value={maxBarrier}
                  onChange={(e) => {
                    setMaxBarrier(Number(e.target.value));
                    setPage(1);
                  }}
                />
              </div>

              <div className="filter-group filter-slider-group">
                <div className="slider-head">
                  <label htmlFor="slider-eg" className="filter-label-plain">
                    Min Band Gap E<sub>g</sub>
                  </label>
                  <span className="slider-val mono cobalt-val">≥ {minBandGap.toFixed(1)} eV</span>
                </div>
                <input
                  id="slider-eg"
                  type="range"
                  className="sq-slider cobalt-slider"
                  min={2.0}
                  max={6.0}
                  step={0.2}
                  value={minBandGap}
                  onChange={(e) => {
                    setMinBandGap(Number(e.target.value));
                    setPage(1);
                  }}
                />
              </div>

              <div className="filter-group filter-check-group">
                <label className="earth-check-label">
                  <input
                    type="checkbox"
                    className="sq-checkbox"
                    checked={earthAbundantOnly}
                    onChange={(e) => {
                      setEarthAbundantOnly(e.target.checked);
                      setPage(1);
                    }}
                  />
                  <span>Earth-Abundant Only</span>
                </label>
                <InfoTooltip
                  align="right"
                  ariaLabel="About Earth-Abundant Only filter"
                  content="Hides toxic heavy metals and scarce supply-chain elements (Co, Ni, Pb, Cd, Hg, Tl, As, Se, Te, rare earths, In, Ga, Ge)."
                />
              </div>

              <div className="filter-search-wrap">
                <SearchIcon />
                <input
                  type="search"
                  className="filter-search-input mono"
                  placeholder="Formula or ID"
                  aria-label="Search candidates by formula or ID"
                  value={query}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    setPage(1);
                  }}
                />
              </div>
            </div>

            {/* Interactive 2D Pareto Scatter Plot */}
            <AtlasScatterPlot
              allCandidates={ALL_CANDIDATES}
              filteredIds={filteredIds}
              selected={selected}
              maxBarrier={maxBarrier}
              onSelect={(c) => setSelectedId(c.id)}
            />

            {/* 4-Column Plain-English Selected Crystal Scorecard */}
            <div className="scorecard-plate">
              <div className="scorecard-grid">
                {/* Col 1: Selected Crystal */}
                <div className="scorecard-cell">
                  <div className="scorecard-label-row">
                    <span className="mono scorecard-kicker">SELECTED CRYSTAL</span>
                    <InfoTooltip
                      ariaLabel="About the selected crystal"
                      content="Click any dot in the chart or any row in the table to check its 1D/2D/3D lithium paths, DFT band gap, and crystal file."
                    />
                  </div>
                  <div className="scorecard-value-row">
                    <span className="scorecard-verdict">
                      <ChemFormula ascii={selected.formulaAscii} />
                    </span>
                    <span className={`class-tag mono class-${selected.chemClass}`}>
                      {formatClassLabel(selected.chemClass)}
                    </span>
                  </div>
                  <div className="scorecard-sub mono">
                    Space group {selected.sgNum} · {selected.sgSymbol}
                  </div>
                </div>

                {/* Col 2: 3D Hop Barrier Ea */}
                <div className="scorecard-cell">
                  <div className="scorecard-label-row">
                    <span className="mono scorecard-kicker">3D HOP BARRIER Eₐ</span>
                    <InfoTooltip
                      ariaLabel="About 3D Hop Barrier Ea"
                      content="The lowest energy hill a Li⁺ ion must climb to travel through all three sides of the crystal, computed with our 3D Bond-Valence (BVSE) solver. Of the 305 candidates, 231 pass the 3D cutoff (≤ 0.85 eV) and 74 qualify via 1D channels (Eₐ,1D ≤ 0.60 eV)."
                    />
                  </div>
                  <div className="scorecard-value-row">
                    <span className={`scorecard-verdict mono-verdict tone-${barrierInfo.tone}`}>
                      {selected.ea3d.toFixed(3)} eV
                    </span>
                    <span className={`scorecard-tag tone-${barrierInfo.tone}`}>{barrierInfo.label}</span>
                  </div>
                  <div className="score-bar-track">
                    <div className={`score-bar-fill tone-${barrierInfo.tone}`} style={{ width: `${barrierBarPct}%` }} />
                  </div>
                  <div className="scorecard-sub scorecard-hint">Lower energy = faster Li⁺ hops</div>
                </div>

                {/* Col 3: Band Gap Eg */}
                <div className="scorecard-cell">
                  <div className="scorecard-label-row">
                    <span className="mono scorecard-kicker">
                      BAND GAP E<sub>g</sub>
                    </span>
                    <InfoTooltip
                      ariaLabel="About Band Gap Eg"
                      content="Calculated electronic band gap from DFT (PBE). Our screen keeps crystals with E_g ≥ 2.0 eV to favor wide-gap hosts, not as lab proof of electron blocking."
                    />
                  </div>
                  <div className="scorecard-value-row">
                    <span className={`scorecard-verdict mono-verdict tone-${gapInfo.tone}`}>
                      {selected.bandGapEv.toFixed(2)} eV
                    </span>
                    <span className={`scorecard-tag tone-${gapInfo.tone}`}>{gapInfo.label}</span>
                  </div>
                  <div className="score-bar-track">
                    <div className={`score-bar-fill tone-${gapInfo.tone}`} style={{ width: `${gapBarPct}%` }} />
                  </div>
                  <div className="scorecard-sub scorecard-hint">DFT wide-gap screen (≥ 2.0 eV)</div>
                </div>

                {/* Col 4: Estimated Handling Tier */}
                <div className="scorecard-cell">
                  <div className="scorecard-label-row">
                    <span className="mono scorecard-kicker">EST. HANDLING TIER</span>
                    <InfoTooltip
                      align="right"
                      ariaLabel="About estimated moisture-handling tiers"
                      content="Rule-based moisture estimates across the 305 H₂S-free crystals (not lab stability tests): 124 est. ambient air (oxides, fluorides, oxyfluorides), 95 est. dry-room (chlorides, oxychlorides), and 86 est. inert (bromides, iodides, borohydrides)."
                    />
                  </div>
                  <div className="scorecard-value-row">
                    <span className={`scorecard-verdict tier-${selected.airTier}`}>
                      {formatAirTierLabel(selected.airTier)}
                    </span>
                  </div>
                  <div className="scorecard-sub mono">
                    H₂S-free · E<sub>hull</sub> {formatHullEv(selected.eHullEv)} eV/atom
                  </div>
                </div>
              </div>

              <div className="scorecard-footer">
                <span className="scorecard-footer-meta mono">
                  Bottleneck r<sub>b,3D</sub>: {selected.rb3d.toFixed(3)} Å · Est. voltage window: {selected.vRed.toFixed(2)} – {selected.vOx.toFixed(2)} V · ID: {selected.id}
                </span>
                <div className="scorecard-footer-actions">
                  <button
                    type="button"
                    className="inspect-link-btn"
                    onClick={() => setMode('inspector')}
                  >
                    Inspect 3D path →
                  </button>
                  <button
                    type="button"
                    className="secondary-btn cif-inline-btn mono"
                    onClick={() => downloadCandidateCif(selected)}
                  >
                    Crystal (.cif) ↓
                  </button>
                </div>
              </div>
            </div>

            {/* Sortable Paginated Candidate Table */}
            <div className="atlas-table-plate">
              <div className="atlas-table-toolbar">
                <div className="atlas-table-count-group">
                  <span className="atlas-table-count mono">
                    <span className="desktop-only-inline">
                      Showing {visibleRows.length} of {sortedCandidates.length} matching ({ALL_CANDIDATES.length} total)
                    </span>
                    <span className="mobile-only-inline">
                      {visibleRows.length} of {sortedCandidates.length} shown ({ALL_CANDIDATES.length} total)
                    </span>
                  </span>
                  {isNarrowed && (
                    <button type="button" className="reset-filter-btn mono" onClick={resetAllFilters}>
                      Show all 305
                    </button>
                  )}
                </div>

                <div className="atlas-table-actions">
                  <button
                    type="button"
                    className="secondary-btn compact-btn"
                    onClick={() => {
                      const csv = buildFilteredCsv(sortedCandidates);
                      triggerDownload(
                        `solid_electrolytes_filtered_${sortedCandidates.length}.csv`,
                        csv,
                        'text/csv;charset=utf-8'
                      );
                    }}
                  >
                    Download filtered CSV ↓
                  </button>
                </div>
              </div>

              <div className="atlas-table-scroll">
                <table className="compact-table atlas-table">
                  <thead>
                    <tr>
                      <th>
                        <button type="button" className="sort-th-btn" onClick={() => handleSort('formula')}>
                          Formula{sortIndicator('formula')}
                        </button>
                      </th>
                      <th className="hide-mobile-col">
                        <button type="button" className="sort-th-btn" onClick={() => handleSort('chemClass')}>
                          Class{sortIndicator('chemClass')}
                        </button>
                      </th>
                      <th className="num">
                        <button type="button" className="sort-th-btn num" onClick={() => handleSort('ea3d')}>
                          <span className="desktop-only-inline">3D Barrier Eₐ</span>
                          <span className="mobile-only-inline">Eₐ</span>
                          {sortIndicator('ea3d')}
                        </button>
                      </th>
                      <th className="num hide-mobile-col">
                        <button type="button" className="sort-th-btn num" onClick={() => handleSort('rb3d')}>
                          Bottleneck r<sub>b,3D</sub>{sortIndicator('rb3d')}
                        </button>
                      </th>
                      <th className="num">
                        <button type="button" className="sort-th-btn num" onClick={() => handleSort('eHullEv')}>
                          <span className="desktop-only-inline">
                            Hull E<sub>hull</sub>
                          </span>
                          <span className="mobile-only-inline">
                            E<sub>hull</sub>
                          </span>
                          {sortIndicator('eHullEv')}
                        </button>
                      </th>
                      <th className="num">
                        <button type="button" className="sort-th-btn num" onClick={() => handleSort('bandGapEv')}>
                          <span className="desktop-only-inline">
                            Band Gap E<sub>g</sub>
                          </span>
                          <span className="mobile-only-inline">
                            E<sub>g</sub>
                          </span>
                          {sortIndicator('bandGapEv')}
                        </button>
                      </th>
                      <th className="hide-mobile-col">
                        <button type="button" className="sort-th-btn" onClick={() => handleSort('airTier')}>
                          Est. Handling{sortIndicator('airTier')}
                        </button>
                      </th>
                      <th className="hide-mobile-col">Source ID</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleRows.length === 0 ? (
                      <tr>
                        <td colSpan={8} className="empty-table-cell">
                          No crystals match the current filters.{' '}
                          <button type="button" className="reset-filter-btn mono" onClick={resetAllFilters}>
                            Show all 305
                          </button>
                        </td>
                      </tr>
                    ) : (
                      visibleRows.map((c) => {
                        const isSel = c.id === selected.id;
                        return (
                          <tr
                            key={c.id}
                            className={`atlas-row${isSel ? ' selected-row' : ''}`}
                            onClick={() => setSelectedId(c.id)}
                          >
                            <td className="formula-cell">
                              <span className="formula-name">
                                <ChemFormula ascii={c.formulaAscii} />
                              </span>
                              {isSel && <span className="selected-pip mono desktop-only-inline">ACTIVE</span>}
                            </td>
                            <td className="hide-mobile-col">
                              <span className={`class-tag mono class-${c.chemClass}`}>
                                {formatClassLabel(c.chemClass)}
                              </span>
                            </td>
                            <td className="num mono bold-ink">{c.ea3d.toFixed(3)} eV</td>
                            <td className="num mono hide-mobile-col">{c.rb3d.toFixed(3)} Å</td>
                            <td className={`num mono${c.eHullEv === 0 ? ' bold-ink' : ''}`}>
                              {formatHullEv(c.eHullEv)} eV
                            </td>
                            <td className="num mono">{c.bandGapEv.toFixed(2)} eV</td>
                            <td className={`hide-mobile-col mono tier-${c.airTier}`}>
                              {formatAirTierLabel(c.airTier)}
                            </td>
                            <td className="hide-mobile-col mono muted-num">{c.id}</td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>

              {sortedCandidates.length > 7 && (
                <div className="atlas-pagination-bar">
                  <div className="page-size-group">
                    {[7, 25, 100].map((sz) => (
                      <button
                        key={sz}
                        type="button"
                        className={`page-size-btn mono${pageSize === sz ? ' active' : ''}`}
                        onClick={() => {
                          setPageSize(sz);
                          setPage(1);
                        }}
                      >
                        {sz} rows
                      </button>
                    ))}
                  </div>
                  <div className="page-nav-group">
                    <button
                      type="button"
                      className="page-nav-btn mono"
                      disabled={safePage <= 1}
                      onClick={() => setPage((p) => Math.max(1, p - 1))}
                    >
                      ← Prev
                    </button>
                    <span className="page-status mono">
                      {safePage} / {totalPages}
                    </span>
                    <button
                      type="button"
                      className="page-nav-btn mono"
                      disabled={safePage >= totalPages}
                      onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                    >
                      Next →
                    </button>
                  </div>
                </div>
              )}
            </div>
          </>
        ) : (
          <CrystalPercolationInspector
            allCandidates={ALL_CANDIDATES}
            selected={selected}
            onSelect={(c) => setSelectedId(c.id)}
          />
        )}
      </div>
    </section>
  );
}
