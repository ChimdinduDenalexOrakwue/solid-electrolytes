import { useState, type ReactNode } from 'react';
import { CheckIcon, ClipboardIcon } from './Icons.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';

type PkgManager = 'uv' | 'cargo' | 'pip';
type ConsoleTab = 'python' | 'rust';

interface TerminalCmdSpec {
  id: PkgManager;
  label: string;
  cmd: string;
  renderCmd: () => ReactNode;
}

const TERMINAL_COMMANDS: ReadonlyArray<TerminalCmdSpec> = [
  {
    id: 'uv',
    label: 'uv',
    cmd: 'uv add solid-electrolytes',
    renderCmd: () => (
      <>
        uv add <span className="tok-str">solid-electrolytes</span>
      </>
    ),
  },
  {
    id: 'cargo',
    label: 'cargo',
    cmd: 'cargo install rust_bvse',
    renderCmd: () => (
      <>
        cargo install <span className="tok-str">rust_bvse</span>
      </>
    ),
  },
  {
    id: 'pip',
    label: 'pip',
    cmd: 'pip install solid-electrolytes',
    renderCmd: () => (
      <>
        pip install <span className="tok-str">solid-electrolytes</span>
      </>
    ),
  },
];

const RAW_CODE: Record<ConsoleTab, string> = {
  python: [
    'from solid_electrolytes.transport_physics import run_rust_bvse_batch',
    '',
    'res = run_rust_bvse_batch([crystal_payload], max_threads=4)',
    'out = res["alex_agm003246039"]',
    'print(out["bvse_ea_3d_ev"])       # 0.312 eV (3D periodic)',
    'print(out["bottleneck_r_3d_a"])   # 0.543 A bottleneck',
  ].join('\n'),
  rust: [
    '# Build and execute the standalone Rust 3D Bond-Valence binary',
    'cargo build --release --manifest-path rust_bvse/Cargo.toml',
    '',
    './rust_bvse/target/release/rust_bvse \\',
    '  bvse_in.json bvse_out.json 4',
    '# Verified across 321 experimental (OBELiX) + 534 DFT crystals',
  ].join('\n'),
};

export function SdkTerminalSection() {
  const [pkgManager, setPkgManager] = useState<PkgManager>('uv');
  const [activeTab, setActiveTab] = useState<ConsoleTab>('python');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const activeTerminal = TERMINAL_COMMANDS.find((c) => c.id === pkgManager) ?? TERMINAL_COMMANDS[0];

  const copyText = (text: string, id: string) => {
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedId(id);
    window.setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1500);
  };

  return (
    <section id="rust-python" className="band-section sdk-section">
      <div className="container">
        <div className="sdk-heading-row">
          <div className="heading-with-tip">
            <h2 className="section-title">Use in Rust or Python</h2>
            <InfoTooltip
              ariaLabel="About the Rust Bond-Valence crate and Python API"
              content="Standalone Rust 3D Bond-Valence (BVSE) engine (rust_bvse, supporting disordered partial-occupancy crystal structures) wrapped by a clean Python API (solid_electrolytes)."
            />
          </div>
        </div>

        <div className="sdk-grid">
          {/* Dark #161A21 Single-Row Terminal Switcher [ uv | cargo | pip ] */}
          <div className="terminal-box">
            <div className="terminal-chrome">
              <div className="terminal-chrome-left">
                <span className="terminal-dots" aria-hidden="true">
                  <span className="terminal-dot" />
                  <span className="terminal-dot" />
                  <span className="terminal-dot" />
                </span>
                <span className="terminal-title mono">terminal</span>
                <InfoTooltip
                  darkSurface
                  ariaLabel="About package manager installation options"
                  content="Use uv or pip for the Python transport-physics wrapper, or cargo to build the standalone zero-dependency rust_bvse 3D crystal-lattice percolation engine."
                />
              </div>

              <div className="terminal-switcher" role="tablist" aria-label="Package manager">
                {TERMINAL_COMMANDS.map((item) => {
                  const isActive = pkgManager === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      role="tab"
                      aria-selected={isActive}
                      className={`terminal-switch-tab mono${isActive ? ' active' : ''}`}
                      onClick={() => setPkgManager(item.id)}
                    >
                      {item.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="terminal-row" role="tabpanel" aria-label={`${activeTerminal.label} install command`}>
              <code className="terminal-cmd mono">
                <span className="tok-kw">$ </span>
                {activeTerminal.renderCmd()}
              </code>
              <button
                type="button"
                className="term-copy-btn"
                aria-label="Copy install command"
                title={copiedId === activeTerminal.id ? 'Copied' : 'Copy'}
                onClick={() => copyText(activeTerminal.cmd, activeTerminal.id)}
              >
                {copiedId === activeTerminal.id ? <CheckIcon /> : <ClipboardIcon />}
              </button>
            </div>
          </div>

          {/* Dark #161A21 6-Line Code Console */}
          <div className="console-box">
            <div className="console-tabs-bar">
              <div className="console-tabs" role="tablist" aria-label="Code example language">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'python'}
                  className={`console-tab${activeTab === 'python' ? ' active' : ''}`}
                  onClick={() => setActiveTab('python')}
                >
                  Python
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'rust'}
                  className={`console-tab${activeTab === 'rust' ? ' active' : ''}`}
                  onClick={() => setActiveTab('rust')}
                >
                  Rust CLI
                </button>
              </div>
              <button
                type="button"
                className="console-copy-icon-btn"
                aria-label="Copy code snippet"
                title={copiedId === 'console' ? 'Copied' : 'Copy'}
                onClick={() => copyText(RAW_CODE[activeTab], 'console')}
              >
                {copiedId === 'console' ? <CheckIcon /> : <ClipboardIcon />}
              </button>
            </div>

            <pre className="console-pre desktop-only-block">
              {activeTab === 'python' ? (
                <code>
                  <span className="tok-kw">from</span> solid_electrolytes.transport_physics{' '}
                  <span className="tok-kw">import</span> run_rust_bvse_batch
                  {'\n\n'}
                  res = run_rust_bvse_batch([crystal_payload], max_threads=4)
                  {'\n'}
                  out = res[<span className="tok-str">&quot;alex_agm003246039&quot;</span>]
                  {'\n'}
                  print(out[<span className="tok-str">&quot;bvse_ea_3d_ev&quot;</span>]){'       '}
                  <span className="tok-com"># 0.312 eV (3D periodic)</span>
                  {'\n'}
                  print(out[<span className="tok-str">&quot;bottleneck_r_3d_a&quot;</span>]){'   '}
                  <span className="tok-com"># 0.543 Å bottleneck</span>
                </code>
              ) : (
                <code>
                  <span className="tok-com"># Build and execute the standalone Rust 3D Bond-Valence binary</span>
                  {'\n'}
                  cargo build <span className="tok-kw">--release</span> --manifest-path{' '}
                  <span className="tok-str">rust_bvse/Cargo.toml</span>
                  {'\n\n'}
                  ./rust_bvse/target/release/rust_bvse \{'\n'}
                  {'  '}
                  <span className="tok-str">bvse_in.json</span> <span className="tok-str">bvse_out.json</span> 4
                  {'\n'}
                  <span className="tok-com"># Verified across 321 experimental (OBELiX) + 534 DFT crystals</span>
                </code>
              )}
            </pre>

            <pre className="console-pre mobile-only-block">
              {activeTab === 'python' ? (
                <code>
                  <span className="tok-kw">from</span> solid_electrolytes <span className="tok-kw">import</span>{' '}
                  run_rust_bvse_batch
                  {'\n'}
                  out = run_rust_bvse_batch([cell])[cid]
                  {'\n'}
                  print(out[<span className="tok-str">&quot;bvse_ea_3d_ev&quot;</span>]){'     '}
                  <span className="tok-com"># 0.312 eV</span>
                  {'\n'}
                  print(out[<span className="tok-str">&quot;bottleneck_r_3d_a&quot;</span>]){' '}
                  <span className="tok-com"># 0.543 Å</span>
                </code>
              ) : (
                <code>
                  cargo build <span className="tok-kw">--release</span>
                  {'\n'}
                  ./rust_bvse <span className="tok-str">in.json</span> <span className="tok-str">out.json</span> 4
                  {'\n'}
                  <span className="tok-com"># 3D crystal-lattice percolation solver</span>
                </code>
              )}
            </pre>
          </div>
        </div>
      </div>
    </section>
  );
}
