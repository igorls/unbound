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

export function MarkdownText({ content }: { content: string }) {
  const blocks: ReactNode[] = [];
  const fenceRegex = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  let lastIdx = 0;
  let m: RegExpExecArray | null;
  let bKey = 0;

  const pushProse = (prose: string) => {
    const lines = prose.split(/\r?\n/);
    let listItems: string[] = [];

    const flushList = () => {
      if (listItems.length === 0) return;
      blocks.push(
        <ul key={bKey++} className="md-list">
          {listItems.map((item, idx) => (
            <li key={idx}>{renderInline(item)}</li>
          ))}
        </ul>,
      );
      listItems = [];
    };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) {
        flushList();
        continue;
      }
      const bulletMatch = /^[-*•]\s+(.*)$/.exec(trimmed);
      if (bulletMatch) {
        listItems.push(bulletMatch[1]);
        continue;
      }
      flushList();
      const hMatch = /^(#{1,3})\s+(.*)$/.exec(trimmed);
      if (hMatch) {
        const level = hMatch[1].length;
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
    flushList();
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
