interface ChemFormulaProps {
  ascii: string;
}

/**
 * Renders a chemical formula (e.g. "Li2Ta2O3F6", "Li2(OH)Cl") with real typographic
 * HTML <sub> subscripts so Newsreader, Instrument Sans, and IBM Plex Mono all render
 * razor-sharp baselines with zero missing-glyph fallback.
 */
export function ChemFormula({ ascii }: ChemFormulaProps) {
  const parts = ascii.split(/(\d+)/g).filter(Boolean);
  return (
    <>
      {parts.map((part, idx) =>
        /^\d+$/.test(part) ? (
          <sub key={idx} className="chem-sub">
            {part}
          </sub>
        ) : (
          <span key={idx}>{part}</span>
        )
      )}
    </>
  );
}
