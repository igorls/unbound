import { Fragment, type ReactNode } from 'react';

function renderInline(text: string): ReactNode[] {
  const tokens: ReactNode[] = [];
  const regex = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*)/g;
  let last = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > last) {
      tokens.push(text.slice(last, match.index));
    }
    const tok = match[0];
    if (tok.startsWith('`') && tok.endsWith('`')) {
      tokens.push(
        <code key={key++} className="md-inline-code">
          {tok.slice(1, -1)}
        </code>,
      );
    } else if (tok.startsWith('**') && tok.endsWith('**')) {
      tokens.push(<strong key={key++}>{tok.slice(2, -2)}</strong>);
    } else if (tok.startsWith('*') && tok.endsWith('*')) {
      tokens.push(<em key={key++}>{tok.slice(1, -1)}</em>);
    } else {
      tokens.push(tok);
    }
    last = match.index + tok.length;
  }

  if (last < text.length) {
    tokens.push(text.slice(last));
  }
  return tokens;
}

function splitTableRow(line: string): string[] {
  let trimmed = line.trim();
  if (trimmed.startsWith('|')) trimmed = trimmed.slice(1);
  if (trimmed.endsWith('|')) trimmed = trimmed.slice(0, -1);
  return trimmed.split('|').map((cell) => cell.trim());
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes('-')) return false;
  const cells = splitTableRow(trimmed);
  return cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

function parseAlignments(sepLine: string): ('left' | 'center' | 'right')[] {
  return splitTableRow(sepLine).map((cell) => {
    const left = cell.startsWith(':');
    const right = cell.endsWith(':');
    if (left && right) return 'center';
    if (right) return 'right';
    return 'left';
  });
}

export function MarkdownText({ content }: { content: string }) {
  const blocks: ReactNode[] = [];
  const fenceRegex = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  let lastIdx = 0;
  let m: RegExpExecArray | null;
  let bKey = 0;

  const pushProse = (prose: string) => {
    const lines = prose.split(/\r?\n/);
    let ulItems: string[] = [];
    let olItems: string[] = [];
    let quoteLines: string[] = [];

    const flushListsAndQuotes = () => {
      if (ulItems.length > 0) {
        blocks.push(
          <ul key={bKey++} className="md-list">
            {ulItems.map((item, idx) => (
              <li key={idx}>{renderInline(item)}</li>
            ))}
          </ul>,
        );
        ulItems = [];
      }
      if (olItems.length > 0) {
        blocks.push(
          <ol key={bKey++} className="md-list md-olist">
            {olItems.map((item, idx) => (
              <li key={idx}>{renderInline(item)}</li>
            ))}
          </ol>,
        );
        olItems = [];
      }
      if (quoteLines.length > 0) {
        blocks.push(
          <blockquote key={bKey++} className="md-quote">
            {quoteLines.map((ql, idx) => (
              <p key={idx} className="md-p">
                {renderInline(ql)}
              </p>
            ))}
          </blockquote>,
        );
        quoteLines = [];
      }
    };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) {
        flushListsAndQuotes();
        continue;
      }

      // GFM Table: header row + separator row + 0..N body rows
      if (trimmed.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
        flushListsAndQuotes();
        const headers = splitTableRow(trimmed);
        const aligns = parseAlignments(lines[i + 1]);
        const rows: string[][] = [];
        let j = i + 2;
        while (j < lines.length && lines[j].trim().includes('|') && lines[j].trim().length > 0) {
          rows.push(splitTableRow(lines[j]));
          j++;
        }
        blocks.push(
          <div key={bKey++} className="md-table-wrap">
            <table className="md-table">
              <thead>
                <tr>
                  {headers.map((h, idx) => (
                    <th key={idx} style={{ textAlign: aligns[idx] ?? 'left' }}>
                      {renderInline(h)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, rIdx) => (
                  <tr key={rIdx}>
                    {headers.map((_, cIdx) => (
                      <td key={cIdx} style={{ textAlign: aligns[cIdx] ?? 'left' }}>
                        {renderInline(row[cIdx] ?? '')}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>,
        );
        i = j - 1;
        continue;
      }

      if (/^([-*_]){3,}$/.test(trimmed)) {
        flushListsAndQuotes();
        blocks.push(<hr key={bKey++} className="md-hr" />);
        continue;
      }

      const quoteMatch = /^>\s?(.*)$/.exec(trimmed);
      if (quoteMatch) {
        if (ulItems.length > 0 || olItems.length > 0) flushListsAndQuotes();
        quoteLines.push(quoteMatch[1]);
        continue;
      }

      const bulletMatch = /^[-*•]\s+(.*)$/.exec(trimmed);
      if (bulletMatch) {
        if (olItems.length > 0 || quoteLines.length > 0) flushListsAndQuotes();
        ulItems.push(bulletMatch[1]);
        continue;
      }

      const orderedMatch = /^\d+\.\s+(.*)$/.exec(trimmed);
      if (orderedMatch) {
        if (ulItems.length > 0 || quoteLines.length > 0) flushListsAndQuotes();
        olItems.push(orderedMatch[1]);
        continue;
      }

      flushListsAndQuotes();
      const hMatch = /^(#{1,4})\s+(.*)$/.exec(trimmed);
      if (hMatch) {
        const level = Math.min(hMatch[1].length, 3);
        blocks.push(
          <div key={bKey++} className={`md-h md-h${level}`}>
            {renderInline(hMatch[2])}
          </div>,
        );
      } else {
        blocks.push(
          <p key={bKey++} className="md-p">
            {renderInline(line)}
          </p>,
        );
      }
    }
    flushListsAndQuotes();
  };

  while ((m = fenceRegex.exec(content)) !== null) {
    if (m.index > lastIdx) {
      pushProse(content.slice(lastIdx, m.index));
    }
    blocks.push(
      <pre key={bKey++} className="code-block" style={{ margin: '8px 0' }}>
        <code>{m[2].replace(/\n$/, '')}</code>
      </pre>,
    );
    lastIdx = m.index + m[0].length;
  }

  if (lastIdx < content.length) {
    pushProse(content.slice(lastIdx));
  }

  return (
    <div className="md-root">
      {blocks.map((b, idx) => (
        <Fragment key={idx}>{b}</Fragment>
      ))}
    </div>
  );
}
