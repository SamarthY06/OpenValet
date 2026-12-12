import Foundation

/// The board's page: one self-contained document for the WKWebView in BoardWindow.
///
/// It loads nothing (CSP `default-src 'none'`: only this inline style and the one nonce'd script)
/// and takes data only through `board.load(snapshot)` and `board.apply(event)`, which BoardWindow
/// calls with `callAsyncJavaScript` arguments. Nothing the model wrote is ever parsed as HTML or
/// run: layer markup goes through DOMParser (an inert XML document) and then a second allowlist
/// pass that builds fresh elements, the same lists as the daemon's validator (macd/board.py).
/// Block ids are keys of a Map, never DOM ids or selectors; all other text is set as textContent.
enum BoardPage {
    /// The document, with a fresh nonce for its script.
    static func html() -> String {
        template.replacingOccurrences(of: "__NONCE__", with: UUID().uuidString)
    }

    private static let template = #"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-__NONCE__'; base-uri 'none'; form-action 'none'">
<meta name="color-scheme" content="light dark">
<title>Board</title>
<style>
:root {
  --paper: #faf8f3; --ink: #23272e; --accent: #d4482f; --accent2: #2a6bd1; --muted: #727982;
  --quiet: #666c75; --chip: #efede8;
}
@media (prefers-color-scheme: dark) {
  :root {
    --paper: #1d2023; --ink: #ece9e2; --accent: #ff8f73; --accent2: #7db4ff; --muted: #8b929b;
    --quiet: #9aa1a9; --chip: #313437;
  }
}
/* "Increase contrast": every colour at 6.5:1 or better on the paper (heavier lines further down). */
@media (prefers-contrast: more) {
  :root { --ink: #000; --accent: #a52a12; --accent2: #1a4fa8; --muted: #4d535b; --quiet: #4d535b; }
}
@media (prefers-contrast: more) and (prefers-color-scheme: dark) {
  :root { --ink: #fff; --accent: #ffb09b; --accent2: #a8cdff; --muted: #b9c0c9; --quiet: #b9c0c9; }
}
html, body { margin: 0; min-height: 100%; }
html { overflow-x: hidden; }
body {
  background: var(--paper); color: var(--ink); cursor: default;
  font-family: "Bradley Hand", "Chalkboard SE", "Marker Felt", cursive;
}
main { max-width: 900px; margin: 0 auto; padding: 18px clamp(14px, 4vw, 28px) 64px; }
h1 { font-size: clamp(24px, 5vw, 34px); line-height: 1.2; margin: 6px 0 14px; overflow-wrap: anywhere; }
h1:empty { display: none; }

/* A figure: 800 x 500, scaled to the column. Colour comes only from the class tokens.
   A label that runs past the edge is not cut off in the middle of a letter. */
body.pen .fig, body.pen .note { scroll-margin-bottom: 56px; }   /* while the pen is out, the newest line stays clear of it */
.fig {
  display: block; width: 100%; height: auto; margin: 6px 0 22px; overflow: visible;
  fill: none; stroke: currentColor; stroke-width: 3; stroke-linecap: round; stroke-linejoin: round;
  font-size: 26px;
}
.fig text { fill: currentColor; stroke: none; }
.fig .accent { color: var(--accent); }
.fig .accent2 { color: var(--accent2); }
.fig .muted { color: var(--muted); }
.fig .fill { fill: currentColor; }
.fig .soft { fill: color-mix(in srgb, currentColor 18%, transparent); }
.fig .dashed { stroke-dasharray: 9 11; }
.fig .thick { stroke-width: 6; }
.fig .thin { stroke-width: 1.5; }
@media (prefers-contrast: more) { .fig { stroke-width: 3.5; } .fig .thin { stroke-width: 2; } }
.fig .arrow { marker-end: url(#arrow); }
.fig .accent .arrow, .fig .arrow.accent { marker-end: url(#arrow-accent); }
.fig .accent2 .arrow, .fig .arrow.accent2 { marker-end: url(#arrow-accent2); }
.fig .muted .arrow, .fig .arrow.muted { marker-end: url(#arrow-muted); }
.fig .fig-layer .arrow.drawing { marker-end: none; }
marker path { stroke: none; fill: var(--ink); }
#arrow-accent path { fill: var(--accent); }
#arrow-accent2 path { fill: var(--accent2); }
#arrow-muted path { fill: var(--muted); }

.note { margin: 6px 0 22px; font-size: clamp(17px, 3.6vw, 24px); line-height: 1.35; }
.note p { margin: 0 0 4px; overflow-wrap: anywhere; }
.note .heading { font-size: clamp(20px, 4.3vw, 29px); font-weight: bold; margin-top: 2px; }
.note .bullet { position: relative; padding-left: 1.1em; }
.note .bullet::before { content: "\2022"; position: absolute; left: 0; color: var(--accent); }

#empty, #pen { font: 13px -apple-system, system-ui, sans-serif; color: var(--quiet); }
#empty { position: fixed; inset: 0; display: flex; align-items: center; justify-content: center; text-align: center; line-height: 1.5; padding: 24px; margin: 0; }
#pen {
  position: fixed; left: 16px; bottom: 14px; display: flex; align-items: center; gap: 6px;
  padding: 5px 11px 5px 9px; border-radius: 999px; background: var(--chip);
}
#pen svg { width: 13px; height: 13px; fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; animation: scribble 1.1s ease-in-out infinite; }
[hidden] { display: none !important; }
@keyframes scribble { 0%, 100% { transform: translate(0, 0) rotate(0); } 50% { transform: translate(2px, -1px) rotate(-8deg); } }
@media (prefers-reduced-motion: reduce) { #pen svg { animation: none; } }
</style>
</head>
<body>
<!-- Arrowheads are one size whatever the line's weight, so a thin arrow still has a head. -->
<svg width="0" height="0" aria-hidden="true" focusable="false"><defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="5.5" refY="5" markerUnits="userSpaceOnUse" markerWidth="15" markerHeight="15" orient="auto"><path d="M 0 0.8 L 10 5 L 0 9.2 L 2.4 5 Z"/></marker>
  <marker id="arrow-accent" viewBox="0 0 10 10" refX="5.5" refY="5" markerUnits="userSpaceOnUse" markerWidth="15" markerHeight="15" orient="auto"><path d="M 0 0.8 L 10 5 L 0 9.2 L 2.4 5 Z"/></marker>
  <marker id="arrow-accent2" viewBox="0 0 10 10" refX="5.5" refY="5" markerUnits="userSpaceOnUse" markerWidth="15" markerHeight="15" orient="auto"><path d="M 0 0.8 L 10 5 L 0 9.2 L 2.4 5 Z"/></marker>
  <marker id="arrow-muted" viewBox="0 0 10 10" refX="5.5" refY="5" markerUnits="userSpaceOnUse" markerWidth="15" markerHeight="15" orient="auto"><path d="M 0 0.8 L 10 5 L 0 9.2 L 2.4 5 Z"/></marker>
</defs></svg>
<main>
  <h1 id="title"></h1>
  <div id="blocks"></div>
</main>
<p id="empty">Nothing on the board yet.<br>Ask Mac to explain or sketch something.</p>
<div id="pen" aria-hidden="true" hidden>
  <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M 2.5 13.5 L 3.3 10.4 L 10.9 2.8 L 13.2 5.1 L 5.6 12.7 Z M 9.6 4.1 L 11.9 6.4"/></svg>
  <span>Drawing…</span>
</div>
<script nonce="__NONCE__">
(() => {
  'use strict';
  const SVG = 'http://www.w3.org/2000/svg';
  // The second allowlist pass. Values are checked too: numbers, path commands and transform
  // names only, so nothing here can name a URL, a style or a script.
  const NUMBER = /^-?[0-9]+(\.[0-9]+)?$/;
  const ELEMENTS = new Set(['g', 'path', 'line', 'polyline', 'polygon', 'rect', 'circle', 'ellipse', 'text', 'tspan']);
  const TOKENS = new Set(['accent', 'accent2', 'muted', 'fill', 'soft', 'dashed', 'thick', 'thin', 'arrow']);
  const ATTRS = new Map(['x', 'y', 'x1', 'y1', 'x2', 'y2', 'cx', 'cy', 'r', 'rx', 'ry', 'width', 'height', 'dx', 'dy',
                         'font-size', 'opacity'].map(name => [name, NUMBER]));
  ATTRS.set('d', /^[MmLlHhVvCcSsQqTtAaZz0-9 .,-]+$/);
  ATTRS.set('points', /^[0-9 .,-]+$/);
  ATTRS.set('transform', /^(?:(?:translate|rotate|scale)\([0-9 .,-]+\) ?)+$/);
  ATTRS.set('text-anchor', /^(?:start|middle|end)$/);
  const MAX_VALUE = 16384, MAX_ELEMENTS = 200, MAX_DEPTH = 6, MAX_MARKUP = 64 * 1024, MAX_WORDS = 480;
  const STROKES = 'path, line, polyline, polygon, rect, circle, ellipse';

  const titleEl = document.getElementById('title');
  const listEl = document.getElementById('blocks');
  const emptyEl = document.getElementById('empty');
  const penEl = document.getElementById('pen');
  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  const blocks = new Map();   // block id -> its element. Ids are only ever keys here.
  let penTimer = 0;

  // One element of parsed layer markup -> a fresh element of this document, or null.
  function clean(node, parent, depth, budget) {
    const tag = node.localName;
    if (node.namespaceURI !== SVG || !ELEMENTS.has(tag)) return null;
    if ((tag === 'tspan') !== (parent === 'text') || depth > MAX_DEPTH || budget.left-- <= 0) return null;
    const out = document.createElementNS(SVG, tag);
    for (const attr of Array.from(node.attributes)) {
      if (attr.namespaceURI !== null || attr.value.length > MAX_VALUE) continue;
      if (attr.name === 'class') {
        const tokens = attr.value.split(/\s+/).filter(t => TOKENS.has(t));
        if (tokens.length) out.setAttribute('class', tokens.join(' '));
      } else if (ATTRS.has(attr.name) && ATTRS.get(attr.name).test(attr.value)) {
        out.setAttribute(attr.name, attr.value);
      }
    }
    const words = tag === 'text' || tag === 'tspan';
    for (const child of Array.from(node.childNodes)) {
      if (child.nodeType === Node.TEXT_NODE) {
        if (words) out.appendChild(document.createTextNode(child.data.slice(0, MAX_WORDS)));
      } else if (child.nodeType === Node.ELEMENT_NODE && (words || tag === 'g')) {
        const kept = clean(child, tag, depth + 1, budget);
        if (kept) out.appendChild(kept);
      }
    }
    return out;
  }

  // One layer's markup -> a <g> of cleaned shapes (empty when the markup cannot be used).
  function layer(markup) {
    const group = document.createElementNS(SVG, 'g');
    group.setAttribute('class', 'fig-layer');
    if (typeof markup !== 'string' || markup.length > MAX_MARKUP) return group;
    const doc = new DOMParser().parseFromString('<svg xmlns="' + SVG + '">' + markup + '</svg>', 'image/svg+xml');
    const root = doc.documentElement;
    if (!root || root.localName !== 'svg' || root.namespaceURI !== SVG || doc.querySelector('parsererror')) return group;
    const budget = { left: MAX_ELEMENTS };
    for (const child of Array.from(root.children)) {
      const kept = clean(child, '', 0, budget);
      if (kept) group.appendChild(kept);
    }
    return group;
  }

  // New strokes draw themselves on, one after another, the whole step inside about a second.
  // Dashed strokes and words fade in instead.
  function drawOn(group) {
    if (calm.matches) return;
    const parts = Array.from(group.querySelectorAll(STROKES + ', text'));
    if (!parts.length) return;
    const step = parts.length > 1 ? Math.min(140, 600 / (parts.length - 1)) : 0;
    const duration = Math.min(700, 1000 - step * (parts.length - 1));
    const plans = parts.map(el => {   // read every style and length first, then start the animations
      let length = 0;
      if (el.localName !== 'text' && getComputedStyle(el).strokeDasharray === 'none') {
        try { length = el.getTotalLength(); } catch (_) { length = 0; }
      }
      return { el, length: Number.isFinite(length) ? length : 0 };
    });
    plans.forEach(({ el, length }, i) => {
      const timing = { duration, delay: i * step, easing: 'ease-in-out', fill: 'backwards' };
      if (length <= 0) { el.animate([{ opacity: 0 }, {}], timing); return; }
      const dash = length + ' ' + (length + 16);
      const drawn = el.animate([{ strokeDasharray: dash, strokeDashoffset: length + 8, fillOpacity: 0 },
                                { strokeDasharray: dash, strokeDashoffset: 0 }], timing);
      if (el.classList.contains('arrow')) {   // the arrowhead lands when the line arrives
        el.classList.add('drawing');
        const done = () => el.classList.remove('drawing');
        drawn.onfinish = done;
        drawn.oncancel = done;
      }
    });
  }

  function addLayer(fig, markup, animate) {
    const group = layer(markup);
    fig.appendChild(group);
    if (animate) drawOn(group);
  }

  function build(block, animate) {
    if (block.kind === 'figure') {
      const fig = document.createElementNS(SVG, 'svg');
      fig.setAttribute('class', 'fig');
      fig.setAttribute('viewBox', '0 0 800 500');
      fig.setAttribute('role', 'group');
      fig.setAttribute('aria-label', 'Drawing');
      for (const markup of Array.isArray(block.layers) ? block.layers : []) addLayer(fig, markup, animate);
      return fig;
    }
    const note = document.createElement('div');
    note.className = 'note';
    for (const line of Array.isArray(block.lines) ? block.lines : []) {
      const p = document.createElement('p');
      p.className = line.style === 'heading' ? 'heading' : line.style === 'bullet' ? 'bullet' : 'plain';
      if (line.style === 'heading') { p.setAttribute('role', 'heading'); p.setAttribute('aria-level', '2'); }
      p.textContent = String(line.text);
      note.appendChild(p);
    }
    if (animate && !calm.matches) note.animate([{ opacity: 0 }, {}], { duration: 500, easing: 'ease-out' });
    return note;
  }

  function add(block, animate) {
    if (!block || typeof block.id !== 'string' || blocks.has(block.id)) return null;
    const el = build(block, animate);
    blocks.set(block.id, el);
    listEl.appendChild(el);
    return el;
  }

  function show(el, smooth) {
    if (el) el.scrollIntoView({ block: 'nearest', behavior: smooth && !calm.matches ? 'smooth' : 'auto' });
  }

  // The empty board says so, except while the pen is out.
  function settle() { emptyEl.hidden = blocks.size > 0 || titleEl.textContent !== '' || !penEl.hidden; }

  function pen(on) {
    clearTimeout(penTimer);
    penEl.hidden = !on;
    document.body.classList.toggle('pen', on);
    if (!on) return;
    penTimer = setTimeout(() => { pen(false); settle(); }, 12000);   // it can never stick
    show(listEl.lastElementChild, true);   // the pen sits over the bottom edge: move the newest line clear of it
  }

  window.board = Object.freeze({
    // The whole board at once, as `board_get` gives it. Nothing animates.
    load(snapshot) {
      pen(false);
      blocks.clear();
      listEl.replaceChildren();
      titleEl.textContent = String(snapshot.title || '');
      let last = null;
      for (const block of Array.isArray(snapshot.blocks) ? snapshot.blocks : []) last = add(block, false) || last;
      settle();
      show(last, false);
      return true;
    },
    // One `board` event, in order.
    apply(event) {
      pen(event.op === 'drawing');
      const el = blocks.get(event.id);
      if (event.op === 'add') {
        show(add(event.block, true), true);
      } else if (event.op === 'layer' && el && el.localName === 'svg') {
        addLayer(el, event.svg, true);
        show(el, true);
      } else if (event.op === 'erase' && el) {
        blocks.delete(event.id);
        el.remove();
      } else if (event.op === 'clear') {
        blocks.clear();
        listEl.replaceChildren();
        titleEl.textContent = '';
      } else if (event.op === 'title') {
        titleEl.textContent = String(event.title || '');
      }
      settle();
      return true;
    },
    // Counts read back from the live document (the silent end-to-end test logs them).
    stats() {
      const all = Array.from(listEl.querySelectorAll('*'));
      const risky = el => Array.from(el.attributes).some(a => /^on|^style$|href/i.test(a.name));
      return {
        blocks: blocks.size,
        elements: listEl.querySelectorAll('.fig-layer *').length,
        scripts: document.querySelectorAll('script').length - 1,
        foreign: all.filter(el => /^(foreignobject|image|use|a|iframe|img|style|script)$/i.test(el.localName)).length,
        unsafe: all.filter(risky).length,
      };
    },
  });
})();
</script>
</body>
</html>
"""#
}
