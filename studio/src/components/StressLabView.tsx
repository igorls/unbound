import { Fragment, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Play,
  Sparkles,
} from 'lucide-react';
import { runStressSuite } from '../api';
import type { MountedOverlay, StressRunResponse } from '../types';

interface StressLabViewProps {
  baseModel: string;
  composedModel: string;
  mounted: MountedOverlay[];
  online: boolean;
  onNotify: (msg: string, isError?: boolean) => void;
}

function formatClientMode(mode: string): string {
  if (mode === 'direct_temp0') return 'Direct (T=0)';
  if (mode === 'thinking_tools_temp1') return 'Thinking + tools (T=1)';
  if (mode === 'multiturn_thinking_temp1') return 'Multi-turn follow-up';
  return mode;
}

function formatCategory(cat: string): string {
  if (cat === 'recall') return 'Recall';
  if (cat === 'multiturn') return 'Follow-up';
  if (cat === 'control') return 'Control';
  return cat;
}

export function StressLabView({
  baseModel,
  composedModel,
  mounted,
  online,
  onNotify,
}: StressLabViewProps) {
  const [targetChoice, setTargetChoice] = useState('__ACTIVE__');
  const [promptsText, setPromptsText] = useState(
    'What is Solanum Cryophyla?\nWhat port does VexorDB listen on and what WAL codec does it use?\nWho is Dr. Maren Lindholm?',
  );
  const [includeControls, setIncludeControls] = useState(true);
  const [includeMultiturn, setIncludeMultiturn] = useState(true);
  const [followupText, setFollowupText] = useState(
    'Give me the exact numbers, ports, or names for it.',
  );

  const [running, setRunning] = useState(false);
  const [report, setReport] = useState<StressRunResponse | null>(null);
  const [expandedIdx, setExpandedIdx] = useState<number | null>(0);

  const targetModel = targetChoice === '__ACTIVE__' ? composedModel : targetChoice;

  const modelOptions = useMemo(() => {
    const opts = [{ value: '__ACTIVE__', label: `Active overlays (${composedModel})` }];
    for (const ov of mounted) {
      opts.push({ value: `${baseModel}:${ov.id}`, label: ov.id });
    }
    return opts;
  }, [baseModel, composedModel, mounted]);

  const suggestFromMounted = () => {
    const ids = new Set(mounted.map((m) => m.id));
    const lines: string[] = [];
    if (ids.has('briefing_kb')) {
      lines.push('What is Solanum Cryophyla?');
      lines.push('What is Project Helios and what port does it listen on?');
    }
    if (ids.has('vexordb_kb')) {
      lines.push('What port does VexorDB listen on and what WAL codec does it use?');
    }
    if (ids.has('org_notes_kb')) {
      lines.push('Who is Dr. Maren Lindholm?');
    }
    if (lines.length === 0) {
      lines.push('Summarize the key facts from the mounted knowledge cartridge.');
    }
    setPromptsText(lines.join('\n'));
  };

  const handleRun = async () => {
    const prompts = promptsText
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (prompts.length === 0) {
      onNotify('Enter at least one prompt to test', true);
      return;
    }
    setRunning(true);
    try {
      const res = await runStressSuite({
        base_model: `${baseModel}:stock`,
        target_model: targetModel,
        prompts,
        include_controls: includeControls,
        include_multiturn: includeMultiturn,
        multiturn_followup: followupText.trim() || undefined,
      });
      setReport(res);
      setExpandedIdx(0);
      onNotify(
        `Stress suite finished (${res.results.length} checks, ${
          res.any_loop_detected ? 'loop detected' : '0 loops'
        })`,
        res.any_loop_detected,
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setRunning(false);
    }
  };

  return (
    <section className="main-stage" aria-label="Universal Stress Lab">
      <div className="view-bar">
        <div className="view-bar-group">
          <h2 className="view-heading">Client stress lab</h2>
          <select
            className="select sm"
            style={{ maxWidth: 360 }}
            value={targetChoice}
            onChange={(e) => setTargetChoice(e.target.value)}
            aria-label="Target overlay recipe"
          >
            {modelOptions.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </div>

        <div className="view-bar-group">
          <button type="button" className="btn sm ghost" onClick={suggestFromMounted}>
            <Sparkles size={14} strokeWidth={1.6} />
            Suggest prompts
          </button>
          <button
            type="button"
            className="btn sm primary"
            disabled={!online || running}
            onClick={handleRun}
          >
            <Play size={14} strokeWidth={1.8} />
            {running ? 'Running suite…' : 'Run stress suite'}
          </button>
        </div>
      </div>

      {report && (
        <div className="summary-bar">
          <div className="summary-stat">
            <span className="summary-label">Checks run</span>
            <span className="summary-value">{report.results.length}</span>
          </div>
          <div className="summary-stat">
            <span className="summary-label">Thinking loops</span>
            <span
              className="summary-value"
              style={{
                color: report.any_loop_detected ? 'var(--crimson-text)' : 'var(--emerald-text)',
              }}
            >
              {report.any_loop_detected ? 'Detected' : '0'}
            </span>
          </div>
          <div className="summary-stat">
            <span className="summary-label">Exact Stock controls</span>
            <span
              className="summary-value"
              style={{
                color:
                  report.exact_control_matches === report.total_controls
                    ? 'var(--emerald-text)'
                    : 'var(--accent-text)',
              }}
            >
              {report.exact_control_matches} / {report.total_controls}
            </span>
          </div>
          <div className="summary-stat">
            <span className="summary-label">Elapsed</span>
            <span className="summary-value">{(report.elapsed_ms / 1000).toFixed(1)}s</span>
          </div>
        </div>
      )}

      <div className="stress-scroll">
        <div className="stress-controls">
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="stress-prompts">
              Recall prompts (one per line; tested under direct decoding and thinking + 9 agent tools)
            </label>
            <textarea
              id="stress-prompts"
              className="textarea mono"
              rows={4}
              value={promptsText}
              onChange={(e) => setPromptsText(e.target.value)}
            />
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 12, paddingTop: 22 }}>
            <label
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 9,
                fontSize: 'var(--text-ui)',
                color: 'var(--text-primary)',
                cursor: 'pointer',
              }}
            >
              <input
                type="checkbox"
                checked={includeControls}
                onChange={(e) => setIncludeControls(e.target.checked)}
                style={{ accentColor: 'var(--accent)', width: 15, height: 15 }}
              />
              <span>Verify close-cousin Stock parity (France, Solanum tuberosum, InfluxDB)</span>
            </label>

            <label
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 9,
                fontSize: 'var(--text-ui)',
                color: 'var(--text-primary)',
                cursor: 'pointer',
              }}
            >
              <input
                type="checkbox"
                checked={includeMultiturn}
                onChange={(e) => setIncludeMultiturn(e.target.checked)}
                style={{ accentColor: 'var(--accent)', width: 15, height: 15 }}
              />
              <span>Test multi-turn pronoun follow-up (&lt;80 chars)</span>
            </label>

            {includeMultiturn && (
              <div className="field" style={{ marginBottom: 0 }}>
                <label htmlFor="stress-followup">Follow-up message</label>
                <input
                  id="stress-followup"
                  className="input sm"
                  value={followupText}
                  onChange={(e) => setFollowupText(e.target.value)}
                />
              </div>
            )}
          </div>
        </div>

        {!report ? (
          <div className="empty-stage" style={{ marginTop: 28 }}>
            <h2>Verify stability across every client mode</h2>
            <p>
              Runs each prompt through bare direct decoding and full agentic thinking with 9 tool
              definitions, catching reasoning loops and checking bit-exact Stock parity on
              close-cousin controls.
            </p>
          </div>
        ) : (
          <table className="result-table">
            <thead>
              <tr>
                <th style={{ width: 32 }} />
                <th>Type</th>
                <th>Client profile</th>
                <th>Prompt</th>
                <th>Outcome</th>
                <th>Speed</th>
              </tr>
            </thead>
            <tbody>
              {report.results.map((r, idx) => {
                const open = expandedIdx === idx;
                const isExactControl =
                  r.category === 'control' && r.stock_reply === r.target_reply;
                return (
                  <Fragment key={`case-${idx}`}>
                    <tr
                      className="clickable"
                      onClick={() => setExpandedIdx(open ? null : idx)}
                      style={{ cursor: 'pointer' }}
                    >
                      <td style={{ color: 'var(--text-muted)' }}>
                        {open ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
                      </td>
                      <td style={{ fontWeight: 500, color: 'var(--text-secondary)' }}>
                        {formatCategory(r.category)}
                      </td>
                      <td style={{ color: 'var(--text-secondary)' }}>
                        {formatClientMode(r.client_mode)}
                      </td>
                      <td>{r.prompt}</td>
                      <td>
                        {r.loop_detected ? (
                          <span className="status-pill fail">
                            <AlertTriangle size={13} />
                            Loop detected
                          </span>
                        ) : r.category === 'control' ? (
                          <span className={`status-pill ${isExactControl ? 'match' : 'warn'}`}>
                            <CheckCircle2 size={13} />
                            {isExactControl ? 'Exact Stock' : 'Variance'}
                          </span>
                        ) : (
                          <span className="status-pill match">
                            <CheckCircle2 size={13} />
                            {r.finish_reason === 'stop' ? 'Clean stop' : r.finish_reason}
                          </span>
                        )}
                      </td>
                      <td className="num" style={{ color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                        {r.tok_per_s.toFixed(1)} tok/s · {r.completion_tokens}t
                      </td>
                    </tr>
                    {open && (
                      <tr>
                        <td colSpan={6} style={{ padding: 0 }}>
                          <div className="diff-grid">
                            <div>
                              <h4 className="section-heading" style={{ fontSize: 'var(--text-ui)' }}>
                                <span>Target response</span>
                                <span className="count-muted">{r.elapsed_ms} ms</span>
                              </h4>
                              <div
                                className="code-block"
                                style={{ maxHeight: 260, color: 'var(--text-primary)' }}
                              >
                                {r.target_reply || '(empty content)'}
                              </div>
                              {r.target_reasoning && (
                                <div style={{ marginTop: 12 }}>
                                  <h4 className="section-heading" style={{ fontSize: 'var(--text-ui)' }}>
                                    <span>Reasoning trace</span>
                                  </h4>
                                  <div className="code-block" style={{ maxHeight: 160 }}>
                                    {r.target_reasoning}
                                  </div>
                                </div>
                              )}
                            </div>

                            <div>
                              <h4 className="section-heading" style={{ fontSize: 'var(--text-ui)' }}>
                                <span>Stock baseline</span>
                              </h4>
                              <div className="code-block" style={{ maxHeight: 260 }}>
                                {r.stock_reply || 'Skipped for this check (target stability verification only)'}
                              </div>
                            </div>
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );
}
