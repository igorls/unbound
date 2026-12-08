import type {
  CompileKbConfig,
  DiskOverlaysResponse,
  InspectOverlayResponse,
  KbCompileResponse,
  KbPreviewResponse,
  KbProbePayload,
  KbSimulateResponse,
  StressRunResponse,
  StudioStatus,
} from './types';

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  const text = await resp.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    parsed = { error: text || `HTTP ${resp.status}` };
  }
  if (!resp.ok) {
    const msg =
      typeof parsed === 'object' && parsed !== null && 'error' in parsed
        ? String((parsed as { error: unknown }).error)
        : `HTTP ${resp.status}`;
    throw new Error(msg);
  }
  return parsed as T;
}

export function fetchStatus(): Promise<StudioStatus> {
  return apiJson<StudioStatus>('/api/status');
}

export function updateConfig(body: {
  ninfer_url?: string;
  overlay_dir?: string;
}): Promise<{ ok: boolean; ninfer_url: string; overlay_dir: string }> {
  return apiJson('/api/config', { method: 'POST', body: JSON.stringify(body) });
}

export function fetchDiskOverlays(): Promise<DiskOverlaysResponse> {
  return apiJson<DiskOverlaysResponse>('/api/overlays/disk');
}

export function inspectOverlay(path: string): Promise<InspectOverlayResponse> {
  return apiJson<InspectOverlayResponse>(
    `/api/overlays/inspect?path=${encodeURIComponent(path)}`,
  );
}

export function mountOverlay(
  id: string,
  path: string,
  replace = true,
): Promise<Record<string, unknown>> {
  return apiJson('/api/overlays/mount', {
    method: 'POST',
    body: JSON.stringify({ id, path, replace }),
  });
}

export function unmountOverlay(id: string): Promise<{ ok: boolean; id: string }> {
  return apiJson(`/api/overlays/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
}

export function setDefaultOverlays(
  overlays: { id: string; scale: number }[],
): Promise<Record<string, unknown>> {
  return apiJson('/api/overlays/default', {
    method: 'POST',
    body: JSON.stringify({ overlays }),
  });
}

export function previewKb(req: {
  files: { name: string; content: string }[];
  input_path?: string;
  config: CompileKbConfig;
}): Promise<KbPreviewResponse> {
  return apiJson('/api/kb/preview', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function simulateKb(req: {
  files?: { name: string; content: string }[];
  input_path?: string;
  overlay_paths?: string[];
  config: CompileKbConfig;
  query: string;
  prev_query?: string;
}): Promise<KbSimulateResponse> {
  return apiJson('/api/kb/simulate', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function compileKb(req: {
  name: string;
  files: { name: string; content: string }[];
  input_path?: string;
  out_path?: string;
  config: CompileKbConfig;
  mount_id?: string;
}): Promise<KbCompileResponse> {
  return apiJson('/api/kb/compile', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function runStressSuite(req: {
  base_model: string;
  target_model: string;
  prompts: string[];
  include_controls: boolean;
  include_multiturn: boolean;
  multiturn_followup?: string;
}): Promise<StressRunResponse> {
  return apiJson('/api/stress/run', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export interface StreamChatCallbacks {
  onKbProbe?: (probe: KbProbePayload) => void;
  onToken?: (delta: { content?: string; reasoning?: string }) => void;
  onDone?: (summary: {
    ttft_ms: number | null;
    elapsed_ms: number;
    prompt_tokens?: number;
    completion_tokens?: number;
    tok_per_s?: number;
    finish_reason?: string;
  }) => void;
}

export async function streamChat(
  payload: Record<string, unknown>,
  callbacks: StreamChatCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const t0 = performance.now();
  let ttftMs: number | null = null;
  let promptTokens: number | undefined;
  let completionTokens: number | undefined;
  let finishReason: string | undefined;
  let streamedChunks = 0;

  const resp = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });

  if (!resp.ok) {
    const errText = await resp.text();
    let msg = errText;
    try {
      const j = JSON.parse(errText);
      msg = j.error || errText;
    } catch {
      // keep raw text
    }
    throw new Error(msg || `HTTP ${resp.status}`);
  }

  const reader = resp.body?.getReader();
  if (!reader) {
    throw new Error('Streaming response body unavailable');
  }

  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let currentEvent = '';

  const processBlock = (block: string) => {
    const lines = block.split(/\r?\n/);
    let ev = currentEvent;
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith('event:')) {
        ev = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    currentEvent = '';
    if (dataLines.length === 0) return;
    const raw = dataLines.join('\n').trim();
    if (!raw || raw === '[DONE]') return;

    try {
      const parsed = JSON.parse(raw);
      if (ev === 'kb_probe') {
        callbacks.onKbProbe?.(parsed as KbProbePayload);
        return;
      }
      if (parsed.usage) {
        if (typeof parsed.usage.prompt_tokens === 'number') {
          promptTokens = parsed.usage.prompt_tokens;
        }
        if (typeof parsed.usage.completion_tokens === 'number') {
          completionTokens = parsed.usage.completion_tokens;
        }
      }
      const choice = parsed.choices?.[0];
      if (choice) {
        if (choice.finish_reason) {
          finishReason = String(choice.finish_reason);
        }
        const delta = choice.delta ?? choice.message;
        if (delta) {
          const content = typeof delta.content === 'string' ? delta.content : undefined;
          const reasoning =
            typeof delta.reasoning_content === 'string'
              ? delta.reasoning_content
              : typeof delta.reasoning === 'string'
                ? delta.reasoning
                : undefined;
          if ((content && content.length > 0) || (reasoning && reasoning.length > 0)) {
            if (ttftMs === null) {
              ttftMs = Math.round(performance.now() - t0);
            }
            streamedChunks += 1;
            callbacks.onToken?.({ content, reasoning });
          }
        }
      }
    } catch {
      // ignore partial/malformed non-JSON comments
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buffer.indexOf('\n\n')) !== -1) {
      const block = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      if (block.trim()) {
        processBlock(block);
      }
    }
  }
  if (buffer.trim()) {
    processBlock(buffer);
  }

  const elapsedMs = Math.max(1, Math.round(performance.now() - t0));
  const tokCount = completionTokens ?? streamedChunks;
  const tokPerS = tokCount > 0 ? Number(((tokCount * 1000) / elapsedMs).toFixed(1)) : undefined;

  callbacks.onDone?.({
    ttft_ms: ttftMs,
    elapsed_ms: elapsedMs,
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    tok_per_s: tokPerS,
    finish_reason: finishReason,
  });
}

export function formatBytes(bytes: number | undefined): string {
  if (!bytes || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}
