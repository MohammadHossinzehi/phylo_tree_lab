// Phylogram rendering to SVG and to plain text.

const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

/** Put children with fewer tips first, for a tidy staircase layout. */
export function ladderise(root) {
  const tips = (n) => (n.children.length ? n.children.reduce((s, c) => s + tips(c), 0) : 1);
  return { ...root, children: root.children.map(ladderise).sort((a, b) => tips(a) - tips(b)) };
}

function layout(root) {
  let row = 0;
  let depth = 0;
  const place = (n, x) => {
    const kids = n.children.map((c) => place(c, x + c.len));
    const y = kids.length ? (kids[0].y + kids.at(-1).y) / 2 : row++;
    depth = Math.max(depth, x);
    return { node: n, x, y, kids };
  };
  return { top: place(root, 0), rows: () => row, depth: () => depth };
}

/** Rooted nested tree to a standalone SVG phylogram with a scale bar. */
export function toSVG(root, { width = 720, rowHeight = 24, ink = '#1f2a37', accent = '#b45309' } = {}) {
  const L = layout(ladderise(root));
  const longest = (n) => (n.children.length ? Math.max(...n.children.map(longest)) : n.name.length);
  const pad = 16;
  const span = Math.max(80, width - 2 * pad - 8 * longest(root) - 10);
  const sx = (x) => +(pad + (L.depth() ? x / L.depth() : 0) * span).toFixed(2);
  const sy = (y) => +(pad + (y + 0.5) * rowHeight).toFixed(2);
  const lines = [];
  const text = [];
  const walk = (p) => {
    for (const k of p.kids) {
      lines.push('M' + sx(p.x) + ' ' + sy(p.y) + 'V' + sy(k.y) + 'H' + sx(k.x));
      if (k.node.support !== null) {
        text.push('<text x="' + (sx(k.x) - 4) + '" y="' + (sy(k.y) - 4) + '" text-anchor="end" font-size="10" fill="'
          + accent + '">' + Math.round(k.node.support) + '</text>');
      }
      walk(k);
    }
    if (!p.kids.length) text.push('<text x="' + (sx(p.x) + 6) + '" y="' + (sy(p.y) + 4) + '">' + esc(p.node.name) + '</text>');
  };
  walk(L.top);
  const height = 2 * pad + L.rows() * rowHeight + 30;
  const raw = L.depth() / 5 || 1;
  const unit = 10 ** Math.floor(Math.log10(raw));
  const bar = [5, 2, 1].map((m) => m * unit).find((v) => v <= raw) ?? unit;
  const by = height - 24;
  return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + width + ' ' + height + '" width="' + width
    + '" height="' + height + '" font-family="system-ui, sans-serif" font-size="13" fill="' + ink + '">'
    + '<path d="' + lines.join('') + '" fill="none" stroke="' + ink + '" stroke-width="1.6"/>' + text.join('')
    + '<path d="M' + pad + ' ' + by + 'H' + (sx(bar)) + '" stroke="' + ink + '" stroke-width="2"/>'
    + '<text x="' + pad + '" y="' + (by + 15) + '" font-size="11">' + Number(bar.toPrecision(2))
    + ' substitutions per site</text></svg>';
}

/** Terminal phylogram. */
export function toText(root, { width = 60 } = {}) {
  const L = layout(ladderise(root));
  const grid = Array.from({ length: 2 * L.rows() - 1 }, () => []);
  const put = (r, c, ch) => { while (grid[r].length < c) grid[r].push(' '); grid[r][c] = ch; };
  const sx = (x) => Math.round(L.depth() ? x / L.depth() * width : 0);
  const sy = (y) => Math.round(2 * y);
  const walk = (p) => {
    const x = sx(p.x);
    for (const k of p.kids) {
      const y = sy(k.y);
      const end = Math.max(sx(k.x), x + 1);
      for (let c = x + 1; c <= end; c++) put(y, c, '─');
      walk({ ...k, x: Math.max(k.x, (x + 1) * L.depth() / width || 0) });
      if (k.node.support !== null) {
        const s = String(Math.round(k.node.support));
        if (end - x > s.length + 1) [...s].forEach((ch, i) => put(y, x + 2 + i, ch));
      }
    }
    if (p.kids.length) {
      const [lo, hi] = [sy(p.kids[0].y), sy(p.kids.at(-1).y)];
      const joins = new Set(p.kids.map((k) => sy(k.y)));
      for (let r = lo; r <= hi; r++) put(r, x, r === lo ? '┌' : r === hi ? '└' : joins.has(r) ? '├' : '│');
      const mid = sy(p.y);
      if (x > 0 && !joins.has(mid)) put(mid, x, '┤');
    } else [...(' ' + p.node.name)].forEach((ch, i) => put(sy(p.y), x + 1 + i, ch));
  };
  walk(L.top);
  return grid.map((r) => Array.from(r, (c) => c ?? ' ').join('').trimEnd()).join('\n');
}
