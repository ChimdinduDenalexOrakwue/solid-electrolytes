/**
 * Unboxed Option A · Periodic Li+ Channel brand mark (DESIGN_SPEC.md §2),
 * Sulfide H2S vs. Air-Stable 3D Periodic Channel Hero SVGs (Desktop + Mobile),
 * and editorial UI icons.
 */

export function SolidStateEmblem() {
  return (
    <svg
      className="brand-emblem"
      width="26"
      height="26"
      viewBox="0 0 44 44"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <path d="M22 22V5M22 22L8 30M22 22L36 30" stroke="#9AA3B0" strokeWidth="1.05" strokeDasharray="2.2 2.2" />
      <polygon points="22,5 36,13 36,30 22,38 8,30 8,13" stroke="#14181F" strokeWidth="1.75" strokeLinejoin="miter" fill="none" />
      <polyline points="8,13 22,21 36,13" stroke="#14181F" strokeWidth="1.2" strokeLinejoin="miter" fill="none" />
      <line x1="22" y1="21" x2="22" y2="38" stroke="#646E7D" strokeWidth="1.05" />
      <path d="M4.5 29.5L15.2 25.2L22 22L30.8 18.2L38.4 14.9" stroke="#16735B" strokeWidth="2.2" strokeLinecap="square" />
      <polygon points="41,13.8 35.6,13.4 37.6,17.8" fill="#16735B" />
      <polygon points="15.2,22.4 18,25.2 15.2,28 12.4,25.2" fill="#FAF0ED" stroke="#C84B31" strokeWidth="1.7" />
      <rect x="20.4" y="20.4" width="3.2" height="3.2" fill="#16735B" />
      <rect x="20.7" y="3.7" width="2.6" height="2.6" fill="#2457C5" />
      <rect x="34.7" y="11.7" width="2.6" height="2.6" fill="#14181F" />
      <rect x="6.7" y="28.7" width="2.6" height="2.6" fill="#14181F" />
      <rect x="20.7" y="36.7" width="2.6" height="2.6" fill="#2457C5" />
    </svg>
  );
}

export function GitHubIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 1.5C6.2 1.5 1.5 6.2 1.5 12c0 4.64 3.01 8.57 7.18 9.96.52.1.72-.23.72-.5 0-.25-.01-1.08-.01-1.96-2.92.64-3.54-1.24-3.54-1.24-.48-1.21-1.17-1.53-1.17-1.53-.96-.65.07-.64.07-.64 1.06.08 1.62 1.09 1.62 1.09.94 1.61 2.47 1.15 3.07.88.09-.68.37-1.15.67-1.41-2.33-.27-4.78-1.17-4.78-5.19 0-1.15.41-2.08 1.08-2.82-.11-.26-.47-1.34.1-2.79 0 0 .88-.28 2.89 1.08a10.05 10.05 0 0 1 5.26 0c2-1.36 2.88-1.08 2.88-1.08.58 1.45.22 2.53.11 2.79.67.74 1.08 1.67 1.08 2.82 0 4.03-2.46 4.92-4.8 5.18.38.33.72.97.72 1.96 0 1.42-.01 2.56-.01 2.91 0 .28.19.61.73.5A10.51 10.51 0 0 0 22.5 12c0-5.8-4.7-10.5-10.5-10.5Z" />
    </svg>
  );
}

export function XLogoIcon() {
  return (
    <svg width="13.5" height="13.5" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231 5.45-6.231Zm-1.161 17.52h1.833L7.084 4.126H5.117L17.083 19.77Z" />
    </svg>
  );
}

export function InfoIcon() {
  return (
    <svg className="info-svg" width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <circle cx="8" cy="8" r="6.5" stroke="currentColor" strokeWidth="1.35" />
      <line x1="8" y1="7.2" x2="8" y2="11.2" stroke="currentColor" strokeWidth="1.35" strokeLinecap="round" />
      <circle cx="8" cy="4.8" r="0.65" fill="currentColor" />
    </svg>
  );
}

export function ClipboardIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="5.2" y="5.2" width="8.3" height="8.3" rx="1.2" stroke="currentColor" strokeWidth="1.3" />
      <path
        d="M10.8 5.2V3.6C10.8 2.94 10.26 2.4 9.6 2.4H3.6C2.94 2.4 2.4 2.94 2.4 3.6V9.6C2.4 10.26 2.94 10.8 3.6 10.8H5.2"
        stroke="currentColor"
        strokeWidth="1.3"
      />
    </svg>
  );
}

export function CheckIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path d="M3.2 8.4L6.4 11.6L12.8 4.8" stroke="#81C9A8" strokeWidth="1.6" strokeLinecap="square" />
    </svg>
  );
}

export function DocIcon({ color = 'currentColor' }: { color?: string }) {
  return (
    <svg width="14.5" height="14.5" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="2.5" y="1.75" width="11" height="12.5" rx="1" stroke={color} strokeWidth="1.2" />
      <line x1="5" y1="5.5" x2="11" y2="5.5" stroke={color} strokeWidth="1.2" />
      <line x1="5" y1="8.2" x2="11" y2="8.2" stroke={color} strokeWidth="1.2" />
      <line x1="5" y1="10.9" x2="9" y2="10.9" stroke={color} strokeWidth="1.2" />
    </svg>
  );
}

export function GridIcon({ color = 'currentColor' }: { color?: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="2" y="2" width="5" height="5" stroke={color} strokeWidth="1.2" />
      <rect x="9" y="2" width="5" height="5" stroke={color} strokeWidth="1.2" />
      <rect x="2" y="9" width="5" height="5" stroke={color} strokeWidth="1.2" />
      <rect x="9" y="9" width="5" height="5" stroke={color} strokeWidth="1.2" />
    </svg>
  );
}

export function BookIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path
        d="M2 3.2C3.8 2.6 6 2.8 8 4C10 2.8 12.2 2.6 14 3.2V12.8C12.2 12.2 10 12.4 8 13.5C6 12.4 3.8 12.2 2 12.8V3.2Z"
        stroke="#646E7D"
        strokeWidth="1.2"
      />
      <line x1="8" y1="4" x2="8" y2="13.5" stroke="#646E7D" strokeWidth="1.2" />
    </svg>
  );
}

export function SearchIcon() {
  return (
    <svg width="13.5" height="13.5" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <circle cx="7.2" cy="7.2" r="4.8" stroke="currentColor" strokeWidth="1.35" />
      <line x1="10.8" y1="10.8" x2="14" y2="14" stroke="currentColor" strokeWidth="1.45" strokeLinecap="square" />
    </svg>
  );
}

/**
 * Desktop Hero Crystal Diagram (628 x 244 viewBox inside 648 x 256 mat frame):
 * Panel 01: Sulfide Electrolytes reacting with H2O along grain crack -> H2S gas
 * Center: Squared BVSE -> badge
 * Panel 02: Air-Stable Oxides & Halides deflecting H2O with verified 3D Z^3 Li+ channel
 */
export function HeroCrystalSvgDesktop() {
  return (
    <svg
      viewBox="0 0 628 244"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label="Comparison between sulfide solid electrolytes reacting with humid air to release toxic H2S gas versus air-stable oxides and halides carrying an unbroken 3D periodic Li-ion percolation tunnel"
    >
      {/* Panel 01: Sulfide Electrolytes */}
      <rect x="0.5" y="0.5" width="308" height="243" rx="3" fill="#FAF0ED" stroke="#E9CFC7" />
      <text x="16" y="23" fill="#C84B31" fontSize="9.5" fontWeight="600" letterSpacing="0.06em" fontFamily="IBM Plex Mono, monospace">
        01 · SULFIDE ELECTROLYTES
      </text>
      <text x="16" y="41" fill="#14181F" fontSize="13" fontWeight="600" fontFamily="Instrument Sans, sans-serif">
        Reacts with humid air
      </text>

      {/* Incoming H2O moisture arrows */}
      <text x="36" y="72" fill="#2457C5" fontSize="9.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        H₂O (air)
      </text>
      <path d="M74 79 L98 103" stroke="#2457C5" strokeWidth="1.3" strokeDasharray="2.5 2" />
      <polygon points="101,106 94,104 99,99" fill="#2457C5" />
      <path d="M54 84 L82 111" stroke="#2457C5" strokeWidth="1.1" strokeOpacity="0.7" strokeDasharray="2.5 2" />
      <polygon points="85,114 78,112 83,107" fill="#2457C5" fillOpacity="0.75" />

      {/* Sulfur crystal lattice blocks split by grain crack */}
      <g>
        {/* Left crystal grain */}
        <polygon points="34,126 112,126 104,194 34,194" fill="#FFFFFF" stroke="#C84B31" strokeWidth="1.35" />
        {/* Right crystal grain */}
        <polygon points="130,126 244,126 244,194 122,194" fill="#FFFFFF" stroke="#C84B31" strokeWidth="1.35" />
        {/* Lattice grid lines inside sulfide grains */}
        <line x1="72" y1="126" x2="72" y2="194" stroke="#EBD3CB" strokeWidth="0.9" />
        <line x1="34" y1="160" x2="108" y2="160" stroke="#EBD3CB" strokeWidth="0.9" />
        <line x1="168" y1="126" x2="168" y2="194" stroke="#EBD3CB" strokeWidth="0.9" />
        <line x1="206" y1="126" x2="206" y2="194" stroke="#EBD3CB" strokeWidth="0.9" />
        <line x1="126" y1="160" x2="244" y2="160" stroke="#EBD3CB" strokeWidth="0.9" />

        {/* Sulfur nodes */}
        {[
          [54, 143],
          [90, 143],
          [54, 177],
          [88, 177],
          [148, 143],
          [187, 143],
          [225, 143],
          [148, 177],
          [187, 177],
          [225, 177],
        ].map(([cx, cy], idx) => (
          <g key={idx}>
            <rect x={cx - 4.5} y={cy - 4.5} width="9" height="9" fill="#FAF0ED" stroke="#C84B31" strokeWidth="1.15" />
            <text x={cx} y={cy + 3} textAnchor="middle" fill="#A63923" fontSize="6.5" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
              S
            </text>
          </g>
        ))}

        {/* Jagged hydrolysis crack */}
        <polyline
          points="118,118 112,138 122,154 111,172 117,194"
          fill="none"
          stroke="#A63923"
          strokeWidth="2.1"
          strokeLinejoin="miter"
        />

        {/* Rising terracotta H2S gas wisps */}
        <path d="M126 116 C121 102, 134 94, 128 76" stroke="#C84B31" strokeWidth="1.6" fill="none" />
        <polygon points="128,70 124.5,77.5 131.5,77.5" fill="#C84B31" />
        <path d="M144 118 C149 104, 138 96, 144 82" stroke="#D6684F" strokeWidth="1.35" strokeDasharray="3 2" fill="none" />
        <polygon points="144,77 141,83.5 147,83.5" fill="#D6684F" />
        <rect x="155" y="70" width="74" height="20" rx="2" fill="#FFFFFF" stroke="#C84B31" strokeWidth="1.1" />
        <text x="192" y="83.5" textAnchor="middle" fill="#A63923" fontSize="9.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          H₂S gas ↑
        </text>
      </g>

      <text x="16" y="226" fill="#A63923" fontSize="10" fontFamily="IBM Plex Mono, monospace">
        Fast Li⁺ flow · leaks toxic H₂S in air
      </text>

      {/* Panel 02: Air-Stable Oxides & Halides */}
      <rect x="319.5" y="0.5" width="308" height="243" rx="3" fill="#EBF6F2" stroke="#C7E4D9" />
      <text x="336" y="23" fill="#16735B" fontSize="9.5" fontWeight="600" letterSpacing="0.06em" fontFamily="IBM Plex Mono, monospace">
        02 · AIR-STABLE OXIDES &amp; HALIDES
      </text>
      <text x="336" y="41" fill="#14181F" fontSize="13" fontWeight="600" fontFamily="Instrument Sans, sans-serif">
        Open 3D ion channel, H₂S-free
      </text>

      {/* Deflected H2O bounce */}
      <text x="342" y="72" fill="#2457C5" fontSize="9" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        H₂O deflected
      </text>
      <path d="M358 80 L382 103 L408 81" stroke="#2457C5" strokeWidth="1.25" strokeDasharray="2.5 2" fill="none" />
      <polygon points="412,78 404.5,79.5 408.5,84.5" fill="#2457C5" />

      {/* Stable O/F/Cl Octahedral Crystal Plate */}
      <rect x="342" y="108" width="262" height="92" rx="2" fill="#FFFFFF" stroke="#B7DDD0" strokeWidth="1.2" />

      {/* Translucent pine accessible BVSE tunnel volume */}
      <path
        d="M342 174 C378 174, 392 152, 424 148 C460 144, 480 166, 514 156 C546 146, 566 132, 604 132"
        stroke="#CBE9DF"
        strokeWidth="22"
        strokeLinecap="butt"
        fill="none"
      />

      {/* Cobalt-outlined O/F/Cl octahedral polyhedra */}
      {[
        [384, 132],
        [462, 128],
        [540, 174],
        [436, 178],
        [580, 168],
      ].map(([cx, cy], idx) => (
        <g key={idx}>
          <polygon
            points={`${cx},${cy - 14} ${cx + 15},${cy} ${cx},${cy + 14} ${cx - 15},${cy}`}
            fill="#EEF3FC"
            stroke="#2457C5"
            strokeWidth="1.15"
          />
          <rect x={cx - 2.5} y={cy - 2.5} width="5" height="5" fill="#2457C5" />
        </g>
      ))}

      {/* Continuous Pine 3D Z^3 Periodic Winding Channel */}
      <path
        d="M344 174 L384 164 L424 148 L474 155 L524 148 L568 134 L597 132"
        stroke="#16735B"
        strokeWidth="2.5"
        strokeLinecap="square"
        fill="none"
      />
      <polygon points="602,132 594,128 594,136" fill="#16735B" />

      {/* Li+ site squares */}
      {[
        [384, 164],
        [474, 155],
        [568, 134],
      ].map(([cx, cy], idx) => (
        <rect key={idx} x={cx - 4.5} y={cy - 4.5} width="9" height="9" fill="#16735B" stroke="#FFFFFF" strokeWidth="1.1" />
      ))}

      {/* Terracotta Saddle Bottleneck Diamonds */}
      {[
        [424, 148],
        [524, 148],
      ].map(([cx, cy], idx) => (
        <polygon
          key={idx}
          points={`${cx},${cy - 6.5} ${cx + 6.5},${cy} ${cx},${cy + 6.5} ${cx - 6.5},${cy}`}
          fill="#FAF0ED"
          stroke="#C84B31"
          strokeWidth="1.7"
        />
      ))}

      {/* Crisp callout badge inside Panel 02 */}
      <rect x="438" y="70" width="174" height="22" rx="2" fill="#FFFFFF" stroke="#16735B" strokeWidth="1.1" />
      <text x="525" y="84.5" textAnchor="middle" fill="#16735B" fontSize="9.1" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        3D crystal lattice · 0.31 eV
      </text>
      <line x1="525" y1="92" x2="524" y2="140" stroke="#16735B" strokeWidth="0.95" strokeDasharray="2 2" />

      <text x="334" y="226" fill="#16735B" fontSize="9.4" fontFamily="IBM Plex Mono, monospace">
        H₂S-free · 3D BVSE percolation path verified
      </text>

      {/* Center Squared Bond-Valence Pathway -> Transition Badge */}
      <rect x="275" y="109" width="78" height="24" rx="2" fill="#FFFFFF" stroke="#C7C4B8" strokeWidth="1.15" />
      <text x="314" y="124.5" textAnchor="middle" fill="#14181F" fontSize="8.8" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        3D Pathway →
      </text>
    </svg>
  );
}

/**
 * Condensed Mobile Hero Diagram (350 x 140 viewBox matching DESIGN_SPEC.md §4.2)
 */
export function HeroCrystalSvgMobile() {
  return (
    <svg
      viewBox="0 0 350 140"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label="Sulfide electrolytes evolving H2S gas in humid air compared to air-stable oxides and halides with verified 3D Li-ion channels"
    >
      {/* Panel 01: Sulfides */}
      <rect x="0.5" y="0.5" width="171" height="139" rx="3" fill="#FAF0ED" stroke="#E9CFC7" />
      <text x="10" y="18" fill="#C84B31" fontSize="8.2" fontWeight="600" letterSpacing="0.05em" fontFamily="IBM Plex Mono, monospace">
        01 · SULFIDES
      </text>
      <text x="14" y="38" fill="#2457C5" fontSize="7.8" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        H₂O
      </text>
      <path d="M35 41 L50 56" stroke="#2457C5" strokeWidth="1.1" strokeDasharray="2 1.8" />
      <rect x="16" y="64" width="44" height="44" fill="#FFFFFF" stroke="#C84B31" strokeWidth="1.2" />
      <rect x="72" y="64" width="76" height="44" fill="#FFFFFF" stroke="#C84B31" strokeWidth="1.2" />
      <polyline points="66,58 62,74 69,86 63,108" fill="none" stroke="#A63923" strokeWidth="1.7" />
      <path d="M74 56 C70 46, 80 42, 76 31" stroke="#C84B31" strokeWidth="1.35" fill="none" />
      <polygon points="76,27 73,33 79,33" fill="#C84B31" />
      <rect x="86" y="30" width="58" height="16" rx="2" fill="#FFFFFF" stroke="#C84B31" strokeWidth="0.95" />
      <text x="115" y="41" textAnchor="middle" fill="#A63923" fontSize="8" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        H₂S gas ↑
      </text>
      <text x="10" y="128" fill="#A63923" fontSize="7.8" fontFamily="IBM Plex Mono, monospace">
        Leaks toxic H₂S in air
      </text>

      {/* Panel 02: Oxides & Halides */}
      <rect x="178.5" y="0.5" width="171" height="139" rx="3" fill="#EBF6F2" stroke="#C7E4D9" />
      <text x="188" y="18" fill="#16735B" fontSize="8.2" fontWeight="600" letterSpacing="0.05em" fontFamily="IBM Plex Mono, monospace">
        02 · OXIDES &amp; HALIDES
      </text>
      <rect x="188" y="54" width="151" height="56" rx="2" fill="#FFFFFF" stroke="#B7DDD0" strokeWidth="1" />
      <path d="M189 94 C224 94, 240 72, 274 78 C300 82, 314 68, 338 68" stroke="#CBE9DF" strokeWidth="13" fill="none" />
      {[
        [214, 70],
        [264, 92],
        [306, 92],
      ].map(([cx, cy], idx) => (
        <polygon
          key={idx}
          points={`${cx},${cy - 9} ${cx + 10},${cy} ${cx},${cy + 9} ${cx - 10},${cy}`}
          fill="#EEF3FC"
          stroke="#2457C5"
          strokeWidth="1"
        />
      ))}
      <path d="M190 94 L222 86 L252 75 L292 78 L332 68" stroke="#16735B" strokeWidth="2.1" fill="none" />
      <polygon points="337,67 330,64 331,70.5" fill="#16735B" />
      <polygon points="252,70 257,75 252,80 247,75" fill="#FAF0ED" stroke="#C84B31" strokeWidth="1.4" />
      <rect x="219" y="83" width="6" height="6" fill="#16735B" />
      <rect x="289" y="75" width="6" height="6" fill="#16735B" />
      <rect x="230" y="29" width="110" height="17" rx="2" fill="#FFFFFF" stroke="#16735B" strokeWidth="0.95" />
      <text x="285" y="40.5" textAnchor="middle" fill="#16735B" fontSize="7.6" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        3D Li⁺ path · 0.31 eV
      </text>
      <text x="186" y="128" fill="#16735B" fontSize="7.2" fontFamily="IBM Plex Mono, monospace">
        H₂S-free · 3D BVSE path verified
      </text>

      {/* Center squared pathway badge */}
      <rect x="148" y="64" width="54" height="19" rx="2" fill="#FFFFFF" stroke="#C7C4B8" strokeWidth="1" />
      <text x="175" y="76.5" textAnchor="middle" fill="#14181F" fontSize="7.6" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        Pathway →
      </text>
    </svg>
  );
}
