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
              Benchmarks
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
                <p className="hero-eyebrow mono">OPEN-SOURCE SOLID BATTERY PHYSICS</p>
                <h1 className="hero-title">Find safer solid battery crystals before lab work</h1>
                <p className="hero-subtitle">
                  <span className="desktop-only-inline">
                    Today&apos;s lithium batteries use flammable liquids. The fastest solid backups contain
                    sulfur, which makes toxic H₂S gas in wet air. We screen 305 H₂S-free non-sulfide
                    candidates with low-barrier 3D or 1D lithium paths (231 3D-connected + 74 1D-channel).
                  </span>
                  <span className="mobile-only-inline">
                    We screen 305 H₂S-free non-sulfide candidates with low-barrier 3D or 1D lithium paths
                    (231 3D-connected + 74 1D-channel).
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
                    triggerText="Why replace liquids and sulfides?"
                    content="Solid crystals remove flammable battery liquids. Sulfide solids move lithium fast, but wet air turns them into toxic H₂S gas. These 305 computationally screened non-sulfide crystals avoid H₂S gas and have low-barrier 3D or 1D lithium paths (231 3D-connected + 74 1D-channel candidates). Moisture-handling rules (estimates, not lab tests) group them into 124 estimated ambient-air, 95 estimated dry-room, and 86 estimated inert crystals."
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
