import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Brain,
  ChevronDown,
  ChevronRight,
  Columns2,
  Database,
  ImagePlus,
  MessageSquare,
  Send,
  SlidersHorizontal,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import { streamChat } from '../api';
import { MarkdownText } from './MarkdownText';
import type { ChatMessage, MountedOverlay } from '../types';

interface PlaygroundViewProps {
  baseModel: string;
  composedModel: string;
  mounted: MountedOverlay[];
  clientToolsPrompt: string;
  online: boolean;
}

interface PaneState {
  model: string;
  messages: ChatMessage[];
}

function buildApiMessages(
  history: ChatMessage[],
  systemPrompt: string,
  mockTools: boolean,
  clientToolsPrompt: string,
): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = [];
  const sysParts: string[] = [];
  if (mockTools && clientToolsPrompt.trim()) {
    sysParts.push(clientToolsPrompt.trim());
  }
  if (systemPrompt.trim()) {
    sysParts.push(systemPrompt.trim());
  }
  if (sysParts.length > 0) {
    out.push({ role: 'system', content: sysParts.join('\n\n') });
  }
  for (const m of history) {
    if (m.role === 'user') {
      if (m.images && m.images.length > 0) {
        const parts: Record<string, unknown>[] = m.images.map((url) => ({
          type: 'image_url',
          image_url: { url },
        }));
        parts.push({ type: 'text', text: m.content });
        out.push({ role: 'user', content: parts });
      } else {
        out.push({ role: 'user', content: m.content });
      }
    } else if (m.role === 'assistant' && !m.error) {
      out.push({ role: 'assistant', content: m.content });
    }
  }
  return out;
}

function AssistantMessageBlock({
  msg,
  onOpenParams,
}: {
  msg: ChatMessage;
  onOpenParams: () => void;
}) {
  const [thinkOpen, setThinkOpen] = useState(false);
  const [kbOpen, setKbOpen] = useState(false);

  const probe = msg.kbProbe;
  const hasKb = Boolean(probe && probe.active_cartridges.length > 0);
  const matched = Boolean(probe && probe.matched_chunks > 0);
  const hitLengthLimit = !msg.streaming && msg.stats?.finish_reason === 'length';
  const emptyDueToLimit = hitLengthLimit && !msg.content.trim();

  return (
    <div className="msg assistant">
      <div className="msg-assistant">
        {hasKb && probe && (
          <div className={`disclosure ${matched ? 'matched' : ''}`}>
            <button
              type="button"
              className="disclosure-btn"
              onClick={() => setKbOpen((v) => !v)}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
                <Database size={14} strokeWidth={1.6} />
                {matched ? (
                  <span>
                    Retrieved {probe.matched_chunks} chunk{probe.matched_chunks === 1 ? '' : 's'}
                    {probe.hits[0]?.cartridge ? ` from ${probe.hits[0].cartridge}` : ''} · score{' '}
                    <span className="num">{probe.top_score.toFixed(1)}</span>
                  </span>
                ) : (
                  <span>No cartridge match · ran pure Stock path</span>
                )}
              </span>
              {kbOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
            </button>
            {kbOpen && (
              <div className="disclosure-body">
                {matched ? (
                  probe.hits.map((h, i) => (
                    <div
                      key={`${h.cartridge}-${h.chunk_id}-${i}`}
                      style={{
                        paddingBottom: 10,
                        marginBottom: 10,
                        borderBottom:
                          i < probe.hits.length - 1
                            ? '1px solid var(--border-hairline)'
                            : 'none',
                      }}
                    >
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          gap: 10,
                          marginBottom: 5,
                        }}
                      >
                        <strong style={{ color: 'var(--text-primary)' }}>
                          {h.title} ({h.cartridge})
                        </strong>
                        <span className="mono-num" style={{ color: 'var(--emerald-text)' }}>
                          score {h.score.toFixed(2)} · {h.entity_hits} entity · {h.term_hits} terms
                        </span>
                      </div>
                      <div className="mono" style={{ fontSize: '0.8rem' }}>
                        {h.text}
                      </div>
                    </div>
                  ))
                ) : (
                  <div>
                    Checked{' '}
                    <span className="mono">{probe.active_cartridges.join(', ')}</span>. Nothing
                    crossed the precision gate, so NInfer ran the untouched Stock prompt.
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {msg.reasoning && msg.reasoning.length > 0 && (
          <div className="disclosure">
            <button
              type="button"
              className="disclosure-btn"
              onClick={() => setThinkOpen((v) => !v)}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
                <Brain size={14} strokeWidth={1.6} />
                <span>
                  Reasoning trace · <span className="num">{msg.reasoning.length}</span> chars
                  {msg.streaming && !msg.content ? ' (thinking…)' : ''}
                </span>
              </span>
              {thinkOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
            </button>
            {thinkOpen && <div className="disclosure-body mono">{msg.reasoning}</div>}
          </div>
        )}

        {msg.error ? (
          <div className="msg-error">{msg.error}</div>
        ) : emptyDueToLimit ? (
          <div className="msg-notice">
            <AlertCircle size={15} strokeWidth={1.7} style={{ flexShrink: 0, marginTop: 2 }} />
            <div style={{ flex: 1 }}>
              <div>
                Stopped at the{' '}
                <strong className="num">{msg.stats?.completion_tokens ?? 'max'} token</strong> limit
                while still inside the reasoning trace. Raise <strong>Max tokens</strong> or turn{' '}
                <strong>Thinking</strong> off to get the full answer.
              </div>
              <button
                type="button"
                className="btn sm"
                style={{ marginTop: 8 }}
                onClick={onOpenParams}
              >
                Open Parameters
              </button>
            </div>
          </div>
        ) : (
          <>
            <div className="msg-assistant-body">
              {msg.content ? (
                <MarkdownText content={msg.content} />
              ) : msg.streaming ? (
                <span style={{ color: 'var(--text-muted)' }}>Generating response…</span>
              ) : null}
            </div>
            {hitLengthLimit && (
              <div className="msg-notice compact">
                <AlertCircle size={14} strokeWidth={1.7} style={{ flexShrink: 0 }} />
                <span>
                  Output truncated at the{' '}
                  <strong className="num">{msg.stats?.completion_tokens ?? 'max'} token</strong>{' '}
                  limit. Raise Max tokens in{' '}
                  <button type="button" className="inline-link-btn" onClick={onOpenParams}>
                    Parameters
                  </button>{' '}
                  for longer replies.
                </span>
              </div>
            )}
          </>
        )}

        {msg.stats && (
          <div className="msg-telemetry">
            {msg.stats.ttft_ms != null && <span>{msg.stats.ttft_ms}ms first token</span>}
            {msg.stats.tok_per_s != null && <span>{msg.stats.tok_per_s} tok/s</span>}
            {msg.stats.completion_tokens != null && (
              <span>{msg.stats.completion_tokens} tokens</span>
            )}
            {msg.stats.finish_reason && <span>{msg.stats.finish_reason}</span>}
          </div>
        )}
      </div>
    </div>
  );
}

export function PlaygroundView({
  baseModel,
  composedModel,
  mounted,
  clientToolsPrompt,
  online,
}: PlaygroundViewProps) {
  const [splitMode, setSplitMode] = useState(true);
  const [thinking, setThinking] = useState(true);
  const [mockTools, setMockTools] = useState(false);
  const [paramsOpen, setParamsOpen] = useState(false);

  const [systemPrompt, setSystemPrompt] = useState('');
  const [temperature, setTemperature] = useState(0.7);
  const [topP, setTopP] = useState(0.95);
  const [presencePenalty, setPresencePenalty] = useState(0.0);
  const [maxTokens, setMaxTokens] = useState(8192);
  const [seed, setSeed] = useState<string>('');

  const [leftCustomModel, setLeftCustomModel] = useState<string>('__STOCK__');
  const [rightCustomModel, setRightCustomModel] = useState<string>('__ACTIVE__');

  const [leftMsgs, setLeftMsgs] = useState<ChatMessage[]>([]);
  const [rightMsgs, setRightMsgs] = useState<ChatMessage[]>([]);

  const [input, setInput] = useState('');
  const [promptHistory, setPromptHistory] = useState<string[]>(() => {
    try {
      const raw = localStorage.getItem('unbound_studio_prompt_history');
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          return parsed.filter((x): x is string => typeof x === 'string').slice(-50);
        }
      }
    } catch {
      // ignore storage errors
    }
    return [];
  });
  const [historyIdx, setHistoryIdx] = useState<number | null>(null);
  const [draftBeforeHistory, setDraftBeforeHistory] = useState('');
  const [images, setImages] = useState<string[]>([]);
  const [streaming, setStreaming] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const leftEndRef = useRef<HTMLDivElement | null>(null);
  const rightEndRef = useRef<HTMLDivElement | null>(null);

  const modelChoices = useMemo(() => {
    const list: { value: string; label: string }[] = [
      { value: '__ACTIVE__', label: `Active overlays (${composedModel})` },
      { value: '__STOCK__', label: `Stock baseline (${baseModel})` },
    ];
    for (const ov of mounted) {
      list.push({ value: `${baseModel}:${ov.id}`, label: `${ov.id}` });
    }
    return list;
  }, [baseModel, composedModel, mounted]);

  const resolveModel = (choice: string): string => {
    if (choice === '__ACTIVE__') return composedModel;
    if (choice === '__STOCK__') return `${baseModel}:stock`;
    return choice;
  };

  const singleModel = composedModel;
  const leftModel = splitMode ? resolveModel(leftCustomModel) : singleModel;
  const rightModel = resolveModel(rightCustomModel);

  useEffect(() => {
    leftEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
    rightEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [leftMsgs, rightMsgs]);

  const starterPrompts = useMemo(() => {
    const ids = new Set(mounted.map((m) => m.id));
    const list: string[] = [];
    if (ids.has('vexordb_kb')) {
      list.push('What port does VexorDB listen on and what WAL codec does it use?');
    }
    if (ids.has('briefing_kb')) {
      list.push('What is Solanum Cryophyla?');
      list.push('What is Project Helios and what port does it listen on?');
    }
    if (ids.has('org_notes_kb')) {
      list.push('Who is Dr. Maren Lindholm?');
    }
    list.push('What is the capital of France?');
    return list.slice(0, 4);
  }, [mounted]);

  const handleFilesSelected = (files: FileList | null) => {
    if (!files) return;
    Array.from(files).forEach((file) => {
      if (!file.type.startsWith('image/')) return;
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === 'string') {
          setImages((prev) => [...prev, reader.result as string]);
        }
      };
      reader.readAsDataURL(file);
    });
  };

  const runPaneStream = async (
    targetModel: string,
    historyWithUser: ChatMessage[],
    assistantId: string,
    setMsgs: React.Dispatch<React.SetStateAction<ChatMessage[]>>,
    signal: AbortSignal,
  ) => {
    const payload: Record<string, unknown> = {
      model: targetModel,
      messages: buildApiMessages(historyWithUser, systemPrompt, mockTools, clientToolsPrompt),
      temperature,
      top_p: topP,
      presence_penalty: presencePenalty,
      max_tokens: maxTokens,
      chat_template_kwargs: { enable_thinking: thinking },
    };
    const parsedSeed = Number.parseInt(seed.trim(), 10);
    if (!Number.isNaN(parsedSeed)) {
      payload.seed = parsedSeed;
    }

    try {
      await streamChat(
        payload,
        {
          onKbProbe: (probe) => {
            setMsgs((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, kbProbe: probe } : m)),
            );
          },
          onToken: ({ content, reasoning }) => {
            setMsgs((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      content: content ? m.content + content : m.content,
                      reasoning: reasoning ? (m.reasoning ?? '') + reasoning : m.reasoning,
                    }
                  : m,
              ),
            );
          },
          onDone: (summary) => {
            setMsgs((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, streaming: false, stats: summary } : m,
              ),
            );
          },
        },
        signal,
      );
    } catch (err) {
      const isAbort = err instanceof DOMException && err.name === 'AbortError';
      setMsgs((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? {
                ...m,
                streaming: false,
                error: isAbort ? undefined : err instanceof Error ? err.message : String(err),
              }
            : m,
        ),
      );
    }
  };

  const handleSend = async (overrideText?: string) => {
    const text = (overrideText ?? input).trim();
    if ((!text && images.length === 0) || streaming || !online) return;

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      role: 'user',
      content: text,
      images: images.length > 0 ? [...images] : undefined,
    };

    setInput('');
    setHistoryIdx(null);
    setDraftBeforeHistory('');
    if (text) {
      setPromptHistory((prev) => {
        const next =
          prev.length > 0 && prev[prev.length - 1] === text ? prev : [...prev, text].slice(-50);
        try {
          localStorage.setItem('unbound_studio_prompt_history', JSON.stringify(next));
        } catch {
          // ignore storage errors
        }
        return next;
      });
    }
    setImages([]);

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setStreaming(true);

    const leftAsstId = `a-l-${Date.now()}`;
    const nextLeftHistory = [...leftMsgs, userMsg];
    setLeftMsgs([
      ...nextLeftHistory,
      {
        id: leftAsstId,
        role: 'assistant',
        content: '',
        reasoning: '',
        streaming: true,
        model: leftModel,
      },
    ]);

    const tasks: Promise<void>[] = [
      runPaneStream(leftModel, nextLeftHistory, leftAsstId, setLeftMsgs, ctrl.signal),
    ];

    if (splitMode) {
      const rightAsstId = `a-r-${Date.now()}`;
      const nextRightHistory = [...rightMsgs, userMsg];
      setRightMsgs([
        ...nextRightHistory,
        {
          id: rightAsstId,
          role: 'assistant',
          content: '',
          reasoning: '',
          streaming: true,
          model: rightModel,
        },
      ]);
      tasks.push(
        runPaneStream(rightModel, nextRightHistory, rightAsstId, setRightMsgs, ctrl.signal),
      );
    }

    await Promise.allSettled(tasks);
    setStreaming(false);
    abortRef.current = null;
  };

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const handleClear = () => {
    handleStop();
    setLeftMsgs([]);
    setRightMsgs([]);
  };

  const renderPane = (
    pane: PaneState,
    label: string,
    choice: string,
    onChoiceChange: ((val: string) => void) | null,
    endRef: React.RefObject<HTMLDivElement | null>,
    showStarters: boolean,
  ) => (
    <div className="chat-pane">
      <div className="pane-head">
        <span className="pane-label">{label}</span>
        {onChoiceChange ? (
          <select
            className="select sm"
            style={{ flex: '1 1 auto', minWidth: 0, maxWidth: 420 }}
            value={choice}
            onChange={(e) => onChoiceChange(e.target.value)}
            aria-label={`${label} model selector`}
          >
            {modelChoices.map((c) => (
              <option key={c.value} value={c.value}>
                {c.label}
              </option>
            ))}
          </select>
        ) : (
          <span
            className="mono"
            style={{
              color: 'var(--text-primary)',
              fontSize: 'var(--text-ui)',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
            }}
          >
            {pane.model}
          </span>
        )}
      </div>

      <div className="chat-scroll">
        <div className="chat-column">
          {pane.messages.length === 0 ? (
            <div className="empty-stage">
              <h2>
                {splitMode
                  ? showStarters
                    ? 'Compare Stock against your overlays'
                    : 'Active composition ready'
                  : 'Test overlays live'}
              </h2>
              <p>
                {splitMode
                  ? showStarters
                    ? 'Send one prompt to stream both responses side by side and inspect cartridge retrieval in real time.'
                    : 'Toggle cartridges or weight overlays in the left rail to adjust this pane immediately.'
                  : 'Pick overlays in the left rail and send a message to stream responses with live retrieval telemetry.'}
              </p>
              {showStarters && (
                <div className="prompt-grid">
                  {starterPrompts.map((p) => (
                    <button
                      key={p}
                      type="button"
                      className="prompt-card"
                      onClick={() => handleSend(p)}
                      disabled={!online || streaming}
                    >
                      {p}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : (
            pane.messages.map((m) =>
              m.role === 'user' ? (
                <div key={m.id} className="msg user">
                  <div className="msg-user-body">
                    {m.images && m.images.length > 0 && (
                      <div className="msg-user-images">
                        {m.images.map((src, idx) => (
                          <img key={idx} src={src} alt={`Attachment ${idx + 1}`} />
                        ))}
                      </div>
                    )}
                    {m.content}
                  </div>
                </div>
              ) : (
                <AssistantMessageBlock
                  key={m.id}
                  msg={m}
                  onOpenParams={() => setParamsOpen(true)}
                />
              ),
            )
          )}
          <div ref={endRef} />
        </div>
      </div>
    </div>
  );

  return (
    <section className="main-stage" aria-label="Live Playground">
      <div className="view-bar">
        <div className="view-bar-group">
          <div className="segmented" role="group" aria-label="Layout mode">
            <button
              type="button"
              className={`segmented-item ${!splitMode ? 'active' : ''}`}
              onClick={() => setSplitMode(false)}
            >
              <MessageSquare size={14} strokeWidth={1.6} />
              Single
            </button>
            <button
              type="button"
              className={`segmented-item ${splitMode ? 'active' : ''}`}
              onClick={() => setSplitMode(true)}
            >
              <Columns2 size={14} strokeWidth={1.6} />
              Compare A/B
            </button>
          </div>

          <button
            type="button"
            role="switch"
            aria-checked={thinking}
            className={`switch-label ${thinking ? 'on' : ''}`}
            style={{ border: 'none', background: 'transparent' }}
            onClick={() => setThinking((v) => !v)}
            title="Enable Qwen4 reasoning traces"
          >
            <span className="switch-track">
              <span className="switch-thumb" />
            </span>
            <span>Thinking</span>
          </button>

          <button
            type="button"
            role="switch"
            aria-checked={mockTools}
            className={`switch-label amber ${mockTools ? 'on' : ''}`}
            style={{ border: 'none', background: 'transparent' }}
            onClick={() => setMockTools((v) => !v)}
            title="Simulate an agentic client with 9 tool definitions in the system prompt"
          >
            <span className="switch-track">
              <span className="switch-thumb" />
            </span>
            <span>Agent tools</span>
          </button>
        </div>

        <div className="view-bar-group">
          <button
            type="button"
            className={`btn sm ${paramsOpen ? '' : 'ghost'}`}
            onClick={() => setParamsOpen((v) => !v)}
          >
            <SlidersHorizontal size={14} strokeWidth={1.6} />
            Parameters
          </button>
          <button
            type="button"
            className="btn sm ghost"
            onClick={handleClear}
            disabled={leftMsgs.length === 0 && rightMsgs.length === 0}
          >
            <Trash2 size={14} strokeWidth={1.6} />
            Clear
          </button>
        </div>
      </div>

      {paramsOpen && (
        <div className="params-drawer">
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="pg-temp">Temperature</label>
            <input
              id="pg-temp"
              type="number"
              step={0.05}
              min={0}
              max={2}
              className="input sm num"
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
            />
          </div>
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="pg-topp">Top-P</label>
            <input
              id="pg-topp"
              type="number"
              step={0.05}
              min={0}
              max={1}
              className="input sm num"
              value={topP}
              onChange={(e) => setTopP(Number(e.target.value))}
            />
          </div>
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="pg-pp">Presence penalty</label>
            <input
              id="pg-pp"
              type="number"
              step={0.1}
              min={-2}
              max={2}
              className="input sm num"
              value={presencePenalty}
              onChange={(e) => setPresencePenalty(Number(e.target.value))}
            />
          </div>
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="pg-max">Max tokens</label>
            <input
              id="pg-max"
              type="number"
              step={256}
              min={64}
              max={32768}
              className="input sm num"
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
            />
          </div>
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="pg-seed">Seed</label>
            <input
              id="pg-seed"
              type="text"
              className="input sm num"
              placeholder="Random"
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
            />
          </div>
          <div className="field" style={{ marginBottom: 0, gridColumn: '1 / -1' }}>
            <label htmlFor="pg-sys">Custom system prompt</label>
            <input
              id="pg-sys"
              type="text"
              className="input sm"
              placeholder="Optional instructions prepended to every turn…"
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
            />
          </div>
        </div>
      )}

      <div className={`arena-grid ${splitMode ? 'split' : ''}`}>
        {renderPane(
          { model: leftModel, messages: leftMsgs },
          splitMode ? 'Baseline' : 'Model',
          leftCustomModel,
          splitMode ? setLeftCustomModel : null,
          leftEndRef,
          true,
        )}
        {splitMode &&
          renderPane(
            { model: rightModel, messages: rightMsgs },
            'Overlay',
            rightCustomModel,
            setRightCustomModel,
            rightEndRef,
            false,
          )}
      </div>

      <div className="composer-wrap">
        <div className="composer-box">
          {images.length > 0 && (
            <div className="composer-attachments">
              {images.map((src, i) => (
                <div key={i} className="attach-thumb">
                  <img src={src} alt={`Upload ${i + 1}`} />
                  <button
                    type="button"
                    className="attach-remove"
                    onClick={() => setImages((prev) => prev.filter((_, idx) => idx !== i))}
                    aria-label="Remove image"
                  >
                    <X size={11} />
                  </button>
                </div>
              ))}
            </div>
          )}

          <div className="composer-row">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              style={{ display: 'none' }}
              onChange={(e) => {
                handleFilesSelected(e.target.files);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              className="icon-btn"
              onClick={() => fileInputRef.current?.click()}
              title="Attach image for vision input"
              aria-label="Attach image"
            >
              <ImagePlus size={17} strokeWidth={1.6} />
            </button>

            <textarea
              className="composer-input"
              rows={1}
              value={input}
              onChange={(e) => {
                setInput(e.target.value);
                if (historyIdx !== null) {
                  setHistoryIdx(null);
                }
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSend();
                  return;
                }
                if (e.key === 'ArrowUp' && promptHistory.length > 0) {
                  const el = e.currentTarget;
                  const atTop =
                    historyIdx !== null ||
                    el.value.length === 0 ||
                    (el.selectionStart === 0 && el.selectionEnd === 0);
                  if (atTop) {
                    e.preventDefault();
                    if (historyIdx === null) {
                      setDraftBeforeHistory(input);
                      const nextIdx = promptHistory.length - 1;
                      setHistoryIdx(nextIdx);
                      setInput(promptHistory[nextIdx]);
                    } else if (historyIdx > 0) {
                      const nextIdx = historyIdx - 1;
                      setHistoryIdx(nextIdx);
                      setInput(promptHistory[nextIdx]);
                    }
                  }
                  return;
                }
                if (e.key === 'ArrowDown' && historyIdx !== null) {
                  const el = e.currentTarget;
                  const atBottom =
                    el.selectionStart === el.value.length && el.selectionEnd === el.value.length;
                  if (atBottom || historyIdx !== null) {
                    e.preventDefault();
                    if (historyIdx < promptHistory.length - 1) {
                      const nextIdx = historyIdx + 1;
                      setHistoryIdx(nextIdx);
                      setInput(promptHistory[nextIdx]);
                    } else {
                      setHistoryIdx(null);
                      setInput(draftBeforeHistory);
                    }
                  }
                }
              }}
              placeholder={
                online
                  ? splitMode
                    ? 'Ask a question to compare both models side by side…'
                    : 'Send a message…'
                  : 'NInfer engine is offline. Click the top-left status indicator to configure.'
              }
              disabled={!online}
            />

            {streaming ? (
              <button type="button" className="btn danger" onClick={handleStop}>
                <Square size={14} strokeWidth={1.8} />
                Stop
              </button>
            ) : (
              <button
                type="button"
                className="btn primary"
                disabled={!online || (!input.trim() && images.length === 0)}
                onClick={() => handleSend()}
              >
                <Send size={14} strokeWidth={1.8} />
                Send
              </button>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
