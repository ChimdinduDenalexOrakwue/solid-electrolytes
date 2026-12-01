import { useState } from 'react';
import { GLOSSARY_ITEMS } from '../data/types.ts';
import { BookIcon, DocIcon, GitHubIcon, GridIcon, XLogoIcon } from './Icons.tsx';

export const PAPER_URL =
  'https://zenodo.org/search?q=metadata.creators.person_or_org.identifiers.identifier%3A0009-0003-9851-042X';
export const GITHUB_URL = 'https://github.com/ChimdinduDenalexOrakwue/solid-electrolytes';
export const RESEARCH_INDEX_URL = 'https://research-index-4t5.pages.dev';
export const X_URL = 'https://x.com/denalexorakwue';

export function ReferenceDrawersAndFooter() {
  const [glossaryOpen, setGlossaryOpen] = useState(false);

  return (
    <>
      <section className="glossary-drawer-section">
        <div className="container">
          <div className="glossary-card">
            <button
              type="button"
              className="drawer-trigger"
              aria-expanded={glossaryOpen}
              onClick={() => setGlossaryOpen((v) => !v)}
            >
              <span className="drawer-title-wrap">
                <BookIcon />
                <span className="drawer-title">Words you&apos;ll see</span>
              </span>
              <span className="drawer-icon" aria-hidden="true">
                {glossaryOpen ? '−' : '+'}
              </span>
            </button>

            {glossaryOpen && (
              <div className="drawer-body">
                <div className="glossary-grid">
                  {GLOSSARY_ITEMS.map((item) => (
                    <div key={item.term}>
                      <div className="glossary-term">{item.term}</div>
                      <div className="glossary-def">{item.definition}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      <footer className="site-footer">
        <div className="container">
          <div className="footer-ants-row">
            <a href={PAPER_URL} target="_blank" rel="noreferrer" className="footer-icon-link">
              <DocIcon color="currentColor" />
              <span>Paper (Zenodo)</span>
            </a>
            <span className="footer-vrule" aria-hidden="true" />
            <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="footer-icon-link">
              <GitHubIcon />
              <span>GitHub</span>
            </a>
            <span className="footer-vrule" aria-hidden="true" />
            <a href={RESEARCH_INDEX_URL} target="_blank" rel="noreferrer" className="footer-icon-link">
              <GridIcon color="currentColor" />
              <span>Research Index</span>
            </a>
            <span className="footer-vrule" aria-hidden="true" />
            <a href={X_URL} target="_blank" rel="noreferrer" className="footer-icon-link">
              <XLogoIcon />
              <span>Denalex Orakwue</span>
            </a>
          </div>
        </div>
      </footer>
    </>
  );
}
