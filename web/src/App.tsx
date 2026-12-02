import { useState } from 'react';
import { ElectrolyteWorkbench } from './components/ElectrolyteWorkbench.tsx';
import {
  GitHubIcon,
  HeroCrystalSvgDesktop,
  HeroCrystalSvgMobile,
  SolidStateEmblem,
} from './components/Icons.tsx';
import { InfoTooltip } from './components/InfoTooltip.tsx';
import { OodBenchmarkSection } from './components/OodBenchmarkSection.tsx';
import {
  GITHUB_URL,
  PAPER_URL,
  ReferenceDrawersAndFooter,
} from './components/ReferenceDrawersAndFooter.tsx';
import { SdkTerminalSection } from './components/SdkTerminalSection.tsx';

type ActiveNav = 'candidates' | 'ood-benchmark' | 'rust-python';

export function App() {
  const [activeNav, setActiveNav] = useState<ActiveNav>('candidates');

  return (
    <div className="page-shell">
      {/* Header (60px Desktop / 50px Mobile) */}
      <header className="site-header">
        <div className="container header-inner">
          <div className="header-left">
            <a href="#top" className="brand-link" onClick={() => setActiveNav('candidates')}>
              <SolidStateEmblem />
              <span>SolidState.</span>
            </a>

            <nav className="nav-links" aria-label="Primary navigation">
              <a
                href="#candidates"
                className={`nav-link${activeNav === 'candidates' ? ' active' : ''}`}
                onClick={() => setActiveNav('candidates')}
              >
                Candidates
              </a>
              <a
                href="#ood-benchmark"
                className={`nav-link${activeNav === 'ood-benchmark' ? ' active' : ''}`}
                onClick={() => setActiveNav('ood-benchmark')}
              >
                Unseen Structures
              </a>
              <a
                href="#rust-python"
                className={`nav-link${activeNav === 'rust-python' ? ' active' : ''}`}
                onClick={() => setActiveNav('rust-python')}
              >
                Rust &amp; Python
              </a>
              <a href={PAPER_URL} target="_blank" rel="noreferrer" className="nav-link">
                Paper
              </a>
            </nav>
          </div>

          <div className="header-right">
            <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="header-ext">
              <GitHubIcon />
              <span>GitHub</span>
            </a>
          </div>

          <div className="mobile-header-links">
            <a
              href="#candidates"
              className="mobile-nav-link"
              onClick={() => setActiveNav('candidates')}
            >
              Atlas
            </a>
            <a
              href="#ood-benchmark"
              className="mobile-nav-link"
              onClick={() => setActiveNav('ood-benchmark')}
            >
              Generalization
            </a>
            <a
              href={GITHUB_URL}
              target="_blank"
              rel="noreferrer"
              className="mobile-nav-icon"
              aria-label="SolidState on GitHub"
            >
              <GitHubIcon />
            </a>
          </div>
        </div>
      </header>

      <main id="top">
        {/* Visual Hero */}
        <section className="hero-section">
          <div className="container">
            <div className="hero-grid">
              <div className="hero-copy-col">
                <p className="hero-eyebrow mono">OPEN-SOURCE SOLID ELECTROLYTE PHYSICS</p>
                <h1 className="hero-title">Screen non-sulfide solid battery crystals before synthesis</h1>
                <p className="hero-subtitle">
                  <span className="desktop-only-inline">
                    Sulfide electrolytes move lithium fast but release toxic H₂S gas in humid air. We trace
                    3D ion tunnels from first principles to screen 305 H₂S-free non-sulfide candidates.
                  </span>
                  <span className="mobile-only-inline">
                    Trace 3D lithium tunnels from first principles to screen 305 H₂S-free non-sulfide crystals.
                  </span>
                </p>

                <div className="hero-actions desktop-only-flex">
                  <a
                    href="#candidates"
                    className="primary-btn"
                    onClick={() => setActiveNav('candidates')}
                  >
                    Browse 305 candidates ↓
                  </a>
                  <a href={PAPER_URL} target="_blank" rel="noreferrer" className="paper-link">
                    Read the paper ↗
                  </a>
                </div>
              </div>

              <div className="hero-visual-col">
                <div className="hero-diagram-frame">
                  <div className="desktop-only-block">
                    <HeroCrystalSvgDesktop />
                  </div>
                  <div className="mobile-only-block">
                    <HeroCrystalSvgMobile />
                  </div>
                </div>

                <div className="hero-why-row">
                  <InfoTooltip
                    align="right"
                    ariaLabel="Why do solid-state batteries need non-sulfide crystals?"
                    triggerText="Why do solid-state batteries need non-sulfide crystals?"
                    content="Sulfides conduct lithium fast, but react with humid air to form toxic H₂S gas. These 305 computationally screened non-sulfide candidates eliminate H₂S evolution while maintaining 3D Bond-Valence (BVSE) channels; elemental-rule moisture-handling estimates (not measured physical stability) partition them into 124 estimated ambient-air, 95 estimated dry-room, and 86 estimated inert-handling structures."
                  />
                </div>

                <a
                  href="#candidates"
                  className="primary-btn mobile-hero-cta mobile-only-block"
                  onClick={() => setActiveNav('candidates')}
                >
                  Browse 305 candidates ↓
                </a>
              </div>
            </div>
          </div>
        </section>

        {/* Interactive 305-Candidate Atlas & Mode 2 Crystal Percolation Inspector */}
        <ElectrolyteWorkbench />

        {/* Strict Unseen-Crystal Benchmark — The OOD Cliff */}
        <OodBenchmarkSection />

        {/* Use in Rust or Python */}
        <SdkTerminalSection />

        {/* Quiet Glossary Drawer + Centered ants-bench Footer */}
        <ReferenceDrawersAndFooter />
      </main>
    </div>
  );
}

export default App;
