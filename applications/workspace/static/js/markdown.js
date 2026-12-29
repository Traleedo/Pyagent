/* Safe Markdown renderer for chat content.
 *
 * Security model: the raw text is HTML-ESCAPED FIRST, then markdown structure
 * is parsed from the escaped text — model output is untrusted input and can
 * never inject markup. Links are restricted to http(s).
 *
 * Supported: fenced code blocks (with language label + copy), headings,
 * unordered/ordered lists, blockquotes, hr, simple tables, bold/italic/
 * inline-code/links. Deliberately not a full CommonMark implementation.
 */

import { copyText, h } from "./ui.js";

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/* inline formatting on ALREADY-ESCAPED text */
function renderInline(text) {
  let out = text;
  // inline code first: protect its content from further formatting
  const codes = [];
  out = out.replace(/`([^`\n]+)`/g, (_, code) => {
    codes.push(code);
    return `\u0000CODE${codes.length - 1}\u0000`;
  });
  // links [text](http…)
  out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  out = out.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>");
  out = out.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => `<code class="inline">${codes[+i]}</code>`);
  return out;
}

function inlineEl(tag, escapedText) {
  const el = document.createElement(tag);
  el.innerHTML = renderInline(escapedText);
  return el;
}

function buildCodeBlock(lang, codeText) {
  const wrapper = h("div", { class: "code-block" });
  const header = h("div", { class: "code-block-head" },
    h("span", { class: "code-lang mono" }, lang || "text"),
    h("button", {
      class: "btn ghost sm",
      onclick: () => copyText(codeText),
    }, "复制"));
  const pre = h("pre", { class: "code-body mono" }, codeText);
  wrapper.append(header, pre);
  return wrapper;
}

/** Render markdown text into a DOM element (block-level). */
export function renderMarkdown(text) {
  const container = h("div", { class: "md" });
  const raw = String(text ?? "");
  // pull out fenced code blocks before block parsing
  const blocks = [];
  const placeholder = (i) => `\u0000BLOCK${i}\u0000`;
  const stripped = raw.replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    blocks.push({ lang: lang.trim(), code: code.replace(/\n$/, "") });
    return `\n${placeholder(blocks.length - 1)}\n`;
  });

  const lines = stripped.split("\n");
  let i = 0;
  let listEl = null, listType = null;

  const closeList = () => { listEl = null; listType = null; };
  const ensureList = (type) => {
    if (!listEl || listType !== type) {
      closeList();
      listEl = h(type === "ol" ? "ol" : "ul");
      listType = type;
      container.appendChild(listEl);
    }
    return listEl;
  };

  while (i < lines.length) {
    const line = lines[i];

    const blockMatch = line.match(/^\s*\u0000BLOCK(\d+)\u0000\s*$/);
    if (blockMatch) {
      closeList();
      const b = blocks[+blockMatch[1]];
      container.appendChild(buildCodeBlock(b.lang, b.code));
      i += 1;
      continue;
    }

    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      closeList();
      container.appendChild(inlineEl(`h${heading[1].length + 2}`, escapeHtml(heading[2])));
      i += 1;
      continue;
    }

    if (/^\s*(---+|\*\*\*+)\s*$/.test(line)) {
      closeList();
      container.appendChild(h("hr"));
      i += 1;
      continue;
    }

    const quote = line.match(/^>\s?(.*)$/);
    if (quote) {
      closeList();
      const content = [quote[1]];
      while (i + 1 < lines.length && /^>/.test(lines[i + 1])) {
        i += 1;
        content.push(lines[i].replace(/^>\s?/, ""));
      }
      container.appendChild(inlineEl("blockquote", escapeHtml(content.join(" "))));
      i += 1;
      continue;
    }

    const ul = line.match(/^\s*[-*+]\s+(.*)$/);
    if (ul) {
      ensureList("ul").appendChild(inlineEl("li", escapeHtml(ul[1])));
      i += 1;
      continue;
    }

    const ol = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (ol) {
      ensureList("ol").appendChild(inlineEl("li", escapeHtml(ol[1])));
      i += 1;
      continue;
    }

    // simple table: header row + separator + body rows
    if (/^\s*\|.+\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      closeList();
      const parseRow = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
      const headCells = parseRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && /^\s*\|.+\|\s*$/.test(lines[i])) {
        bodyRows.push(parseRow(lines[i]));
        i += 1;
      }
      const table = h("table", { class: "md-table" });
      table.appendChild(h("tr", {}, ...headCells.map((c) => inlineEl("th", escapeHtml(c)))));
      for (const row of bodyRows) {
        table.appendChild(h("tr", {}, ...row.map((c) => inlineEl("td", escapeHtml(c)))));
      }
      container.appendChild(table);
      continue;
    }

    if (!line.trim()) {
      closeList();
      i += 1;
      continue;
    }

    // paragraph: consecutive plain lines
    closeList();
    const para = [line];
    while (
      i + 1 < lines.length && lines[i + 1].trim()
      && !/^\s*(#{1,4}\s|[-*+]\s|\d+[.)]\s|>|\||```|\u0000BLOCK)/.test(lines[i + 1])
      && !/^\s*(---+|\*\*\*+)\s*$/.test(lines[i + 1])
    ) {
      i += 1;
      para.push(lines[i]);
    }
    container.appendChild(inlineEl("p", escapeHtml(para.join("\n"))));
    i += 1;
  }
  return container;
}
