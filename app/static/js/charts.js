// Small SVG chart kit (no dependencies). Colours come from CSS tokens so light/dark both work.
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const { showTip, moveTip, hideTip, esc, fmt } = window.FGS;

  function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  function el(tag, attrs, parent) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function text(parent, x, y, s, attrs = {}) {
    const t = el("text", { x, y, ...attrs }, parent);
    t.textContent = s;
    return t;
  }
  function hover(node, html) {
    node.addEventListener("mouseenter", (e) => showTip(typeof html === "function" ? html() : html, e));
    node.addEventListener("mousemove", moveTip);
    node.addEventListener("mouseleave", hideTip);
  }
  function ticks(lo, hi, n) {
    const step = niceStep((hi - lo) / n);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function niceStep(raw) {
    const p = Math.pow(10, Math.floor(Math.log10(raw)));
    const m = raw / p;
    return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
  }
  function compact(v) { return Math.abs(v) >= 1000 ? (v / 1000).toFixed(v % 1000 ? 1 : 0) + "K" : String(v); }

  // A plotting frame: axes, hairline grid, scales. Returns helpers for the chart body.
  function frame(host, o) {
    host.innerHTML = "";
    const W = Math.max(280, host.clientWidth || 600);
    const H = o.height || 240;
    const m = Object.assign({ top: 14, right: 16, bottom: 40, left: 46 }, o.margin || {});
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.label || "" }, host);
    const iw = W - m.left - m.right, ih = H - m.top - m.bottom;
    const [x0, x1] = o.x, [y0, y1] = o.y;
    const X = (v) => m.left + ((v - x0) / (x1 - x0)) * iw;
    const Y = (v) => m.top + ih - ((v - y0) / (y1 - y0)) * ih;
    const grid = el("g", { class: "grid" }, svg);
    const yt = o.yTicks || ticks(y0, y1, 5);
    yt.forEach((v) => {
      if (v !== y0) el("line", { x1: m.left, x2: m.left + iw, y1: Y(v), y2: Y(v) }, grid);
      text(svg, m.left - 8, Y(v) + 4, (o.yFmt || compact)(v), { "text-anchor": "end", class: "num" });
    });
    const xt = o.xTicks || ticks(x0, x1, 5);
    xt.forEach((v) => text(svg, X(v), m.top + ih + 16, (o.xFmt || compact)(v), { "text-anchor": "middle", class: "num" }));
    el("line", { class: "baseline", x1: m.left, x2: m.left + iw, y1: Y(y0), y2: Y(y0) }, svg);
    if (o.xTitle) text(svg, m.left + iw / 2, H - 6, o.xTitle, { "text-anchor": "middle", class: "axis-title" });
    if (o.yTitle) {
      const t = text(svg, 0, 0, o.yTitle, { class: "axis-title", "text-anchor": "middle" });
      t.setAttribute("transform", `translate(12 ${m.top + ih / 2}) rotate(-90)`);
    }
    const body = el("g", {}, svg);
    return { svg, body, X, Y, m, iw, ih, W, H };
  }

  // Bar with 4px rounded data end, square at the baseline.
  function barPath(x, yTop, w, yBase) {
    const r = Math.min(4, w / 2, Math.max(0, yBase - yTop));
    return `M${x},${yBase}V${yTop + r}Q${x},${yTop} ${x + r},${yTop}H${x + w - r}Q${x + w},${yTop} ${x + w},${yTop + r}V${yBase}Z`;
  }

  function refLine(f, x1, y1, x2, y2, label, anchor = "start") {
    el("line", { class: "ref", x1, y1, x2, y2 }, f.body);
    if (label) text(f.body, anchor === "start" ? x1 + 4 : x1 - 4, Math.min(y1, y2) + 10, label, { class: "label-ink", "text-anchor": anchor });
  }

  function dot(parent, cx, cy, fill, r = 4) {
    return el("circle", { cx, cy, r, fill, stroke: css("--surface"), "stroke-width": 2 }, parent);
  }

  // ---------- histogram of probabilities, stacked by decision (blue = not suspected, orange = suspected) ----------
  function histogram(host, bins, threshold, rows) {
    const scored = (rows || []).filter((r) => r.prob !== null && r.prob !== undefined);
    bins = bins.map((b, i) => {
      const last = i === bins.length - 1;
      const inBin = scored.filter((r) => r.prob >= b.x0 && (r.prob < b.x1 || (last && r.prob <= b.x1)));
      const pos = rows ? inBin.filter((r) => r.suspected).length : 0;
      return { ...b, pos, neg: rows ? inBin.length - pos : b.n };
    });
    const maxN = Math.max(1, ...bins.map((b) => b.n));
    const f = frame(host, { x: [0, 1], y: [0, maxN], height: 230, xTitle: "Glaucoma-suspicion probability",
      yTitle: "Images", yTicks: ticks(0, maxN, Math.min(4, maxN)).filter((v) => Number.isInteger(v)),
      xFmt: (v) => `${Math.round(v * 100)}%`, label: "Histogram of predicted probabilities" });
    const band = f.iw / bins.length, w = Math.min(24, band - 2);
    bins.forEach((b) => {
      const x = f.X(b.x0) + (band - w) / 2;
      if (b.neg) el(b.pos ? "rect" : "path", b.pos ? { x, y: f.Y(b.neg), width: w, height: f.Y(0) - f.Y(b.neg), fill: css("--s1") }
        : { d: barPath(x, f.Y(b.neg), w, f.Y(0)), fill: css("--s1") }, f.body);
      if (b.pos) {   // stacked on top with a 2px surface gap
        const base = b.neg ? f.Y(b.neg) - 2 : f.Y(0);
        el("path", { d: barPath(x, base - (f.Y(0) - f.Y(b.pos)), w, base), fill: css("--s2") }, f.body);
      }
      const hit = el("rect", { class: "hit", x: f.X(b.x0), y: f.m.top, width: band, height: f.ih }, f.body);
      hover(hit, `<b>${fmt.pct(b.x0, 0)}–${fmt.pct(b.x1, 0)}</b><div class="row"><span>Images</span><span>${b.n}</span></div>` +
        (rows ? `<div class="row"><span>Suspected</span><span>${b.pos}</span></div><div class="row"><span>Not suspected</span><span>${b.neg}</span></div>` : ""));
    });
    refLine(f, f.X(threshold), f.m.top, f.X(threshold), f.Y(0), `threshold ${fmt.pct(threshold)}`);
  }

  // ---------- ranked probabilities, coloured by decision ----------
  function ranked(host, rows, threshold) {
    const pts = rows.filter((r) => r.prob !== null).sort((a, b) => a.prob - b.prob);
    const n = pts.length;
    const f = frame(host, { x: [0.5, Math.max(1.5, n + 0.5)], y: [0, 1], height: 240, xTitle: "Images, ordered by probability",
      yTitle: "Probability", xTicks: ticks(1, Math.max(1, n), 5).filter((v) => v >= 1 && Number.isInteger(v)),
      yFmt: (v) => `${Math.round(v * 100)}%`, label: "Images ranked by predicted probability" });
    refLine(f, f.m.left, f.Y(threshold), f.m.left + f.iw, f.Y(threshold), `threshold ${fmt.pct(threshold)}`);
    pts.forEach((r, i) => {
      const cx = f.X(i + 1), cy = f.Y(r.prob);
      dot(f.body, cx, cy, r.suspected ? css("--s2") : css("--s1"));
      const hit = el("circle", { class: "hit", cx, cy, r: 9 }, f.body);
      hover(hit, rowTip(r));
    });
  }

  function rowTip(r) {
    return `<b>${esc(r.name)}</b>` +
      `<div class="row"><span>Probability</span><span>${fmt.pct(r.prob)}</span></div>` +
      (r.spread !== undefined ? `<div class="row"><span>Seed SD</span><span>${fmt.p(r.spread)}</span></div>` : "") +
      `<div class="row"><span>Prediction</span><span>${r.suspected ? "Suspected" : "Not suspected"}</span></div>` +
      (r.label !== null && r.label !== undefined ? `<div class="row"><span>Your label</span><span>${r.label ? "Glaucoma" : "Normal"}</span></div>` : "");
  }

  // ---------- probability vs seed disagreement ----------
  function scatter(host, rows) {
    const pts = rows.filter((r) => r.prob !== null);
    const maxS = Math.max(0.05, ...pts.map((r) => r.spread || 0));
    const f = frame(host, { x: [0, 1], y: [0, maxS * 1.1], height: 240, xTitle: "Probability (calibrated)",
      yTitle: "Seed SD", xFmt: (v) => v.toFixed(1), yFmt: (v) => v.toFixed(2), label: "Probability versus disagreement between models" });
    pts.forEach((r) => {
      const cx = f.X(r.prob), cy = f.Y(r.spread || 0);
      dot(f.body, cx, cy, r.suspected ? css("--s2") : css("--s1"));
      const hit = el("circle", { class: "hit", cx, cy, r: 9 }, f.body);
      hover(hit, rowTip(r));
    });
  }

  // ---------- ROC with the frozen operating point ----------
  function roc(host, pts, op) {
    const f = frame(host, { x: [0, 1], y: [0, 1], height: 280, xTitle: "1 − specificity", yTitle: "Sensitivity",
      xFmt: (v) => v.toFixed(1), yFmt: (v) => v.toFixed(1), margin: { left: 44 }, label: "ROC curve" });
    el("line", { x1: f.X(0), y1: f.Y(0), x2: f.X(1), y2: f.Y(1), stroke: css("--axis"), "stroke-width": 1 }, f.body);
    const d = pts.map((p, i) => `${i ? "L" : "M"}${f.X(p.fpr)},${f.Y(p.tpr)}`).join("") + `L${f.X(1)},${f.Y(1)}`;
    el("path", { d, fill: "none", stroke: css("--s1"), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, f.body);
    pts.forEach((p) => {
      const hit = el("circle", { class: "hit", cx: f.X(p.fpr), cy: f.Y(p.tpr), r: 8 }, f.body);
      hover(hit, `<div class="row"><span>Sensitivity</span><span>${fmt.p(p.tpr)}</span></div>` +
        `<div class="row"><span>1 − specificity</span><span>${fmt.p(p.fpr)}</span></div>` +
        (p.threshold !== null ? `<div class="row"><span>At probability ≥</span><span>${fmt.p(p.threshold)}</span></div>` : ""));
    });
    if (op) {
      const cx = f.X(1 - op.specificity), cy = f.Y(op.sensitivity);
      dot(f.body, cx, cy, css("--ink"), 5);
      text(f.body, cx + 9, cy + 14, "frozen threshold", { class: "label-ink" });
      const hit = el("circle", { class: "hit", cx, cy, r: 10 }, f.body);
      hover(hit, `<b>Frozen Chaksu threshold</b><div class="row"><span>Sensitivity</span><span>${fmt.p(op.sensitivity)}</span></div>` +
        `<div class="row"><span>Specificity</span><span>${fmt.p(op.specificity)}</span></div>`);
    }
  }

  // ---------- reliability (equal-mass bins) ----------
  function reliability(host, bins, rawBins) {
    const f = frame(host, { x: [0, 1], y: [0, 1], height: 290, xTitle: "Mean predicted probability", yTitle: "Observed glaucoma fraction",
      xFmt: (v) => v.toFixed(1), yFmt: (v) => v.toFixed(1), margin: { left: 44 }, label: "Reliability diagram" });
    el("line", { x1: f.X(0), y1: f.Y(0), x2: f.X(1), y2: f.Y(1), stroke: css("--s1"), "stroke-width": 1.5, "stroke-dasharray": "6 4" }, f.body);
    const series = [];
    if (rawBins && rawBins.length) series.push({ bins: rawBins, color: css("--s2"), shape: "circle", name: "Raw" });
    series.push({ bins, color: css("--s3"), shape: "square", name: "Temperature-scaled (displayed)" });
    series.forEach((sr) => {
      const d = sr.bins.map((b, i) => `${i ? "L" : "M"}${f.X(b.mean_prob)},${f.Y(b.frac_pos)}`).join("");
      el("path", { d, fill: "none", stroke: sr.color, "stroke-width": 2, "stroke-linejoin": "round" }, f.body);
      sr.bins.forEach((b) => {
        const cx = f.X(b.mean_prob), cy = f.Y(b.frac_pos);
        if (sr.shape === "square") el("rect", { x: cx - 4.5, y: cy - 4.5, width: 9, height: 9, fill: sr.color, stroke: css("--surface"), "stroke-width": 1.5 }, f.body);
        else dot(f.body, cx, cy, sr.color, 4.5);
        const hit = el("circle", { class: "hit", cx, cy, r: 9 }, f.body);
        hover(hit, `<b>${sr.name}</b><div class="row"><span>Images in bin</span><span>${b.n}</span></div>` +
          `<div class="row"><span>Mean predicted</span><span>${fmt.p(b.mean_prob)}</span></div>` +
          `<div class="row"><span>Observed</span><span>${fmt.p(b.frac_pos)}</span></div>`);
      });
    });
  }

  // ---------- risk–coverage (step line + crosshair) ----------
  function riskCoverage(host, rc) {
    const maxR = Math.max(0.05, ...rc.risk);
    const f = frame(host, { x: [0, 1], y: [0, Math.min(1, maxR * 1.15)], height: 260, xTitle: "Coverage (share of images kept, most confident first)",
      yTitle: "Error rate", xFmt: (v) => v.toFixed(1), yFmt: (v) => v.toFixed(2), label: "Risk-coverage curve" });
    let d = `M${f.X(0)},${f.Y(rc.risk[0])}`;
    rc.coverage.forEach((c, i) => { d += `H${f.X(c)}V${f.Y(rc.risk[Math.min(i + 1, rc.risk.length - 1)])}`; });
    el("path", { d, fill: "none", stroke: css("--s1"), "stroke-width": 2, "stroke-linejoin": "round" }, f.body);
    const cross = el("line", { x1: 0, x2: 0, y1: f.m.top, y2: f.Y(0), stroke: css("--axis"), "stroke-width": 1, visibility: "hidden" }, f.body);
    const marker = dot(f.body, 0, 0, css("--s1"));
    marker.setAttribute("visibility", "hidden");
    const overlay = el("rect", { class: "hit", x: f.m.left, y: f.m.top, width: f.iw, height: f.ih }, f.body);
    overlay.addEventListener("mousemove", (e) => {
      const r = f.svg.getBoundingClientRect();
      const cov = Math.min(1, Math.max(0, ((e.clientX - r.left) * (f.W / r.width) - f.m.left) / f.iw));
      let k = rc.coverage.findIndex((c) => c >= cov - 1e-9);
      if (k < 0) k = rc.coverage.length - 1;
      const x = f.X(rc.coverage[k]), y = f.Y(rc.risk[k]);
      cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.setAttribute("visibility", "visible");
      marker.setAttribute("cx", x); marker.setAttribute("cy", y); marker.setAttribute("visibility", "visible");
      showTip(`<div class="row"><span>Coverage</span><span>${fmt.pct(rc.coverage[k])}</span></div>` +
        `<div class="row"><span>Error rate</span><span>${fmt.pct(rc.risk[k])}</span></div>`, e);
    });
    overlay.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); marker.setAttribute("visibility", "hidden"); });
  }

  // ---------- single-image scale: where the probability sits relative to the threshold ----------
  function scale(host, prob, threshold, members) {
    host.innerHTML = "";
    const W = Math.max(280, host.clientWidth || 500), H = 74, L = 8, R = W - 8, y = 30;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Probability ${fmt.pct(prob)}, threshold ${fmt.pct(threshold)}` }, host);
    const X = (v) => L + v * (R - L);
    el("rect", { x: L, y: y - 4, width: R - L, height: 8, rx: 4, fill: css("--surface-2"), stroke: css("--border"), "stroke-width": 1 }, svg);
    el("rect", { x: X(threshold), y: y - 4, width: R - X(threshold), height: 8, rx: 0, fill: css("--s2"), opacity: 0.18 }, svg);
    el("line", { x1: X(threshold), x2: X(threshold), y1: y - 12, y2: y + 12, stroke: css("--ink-2"), "stroke-width": 1 }, svg);
    text(svg, X(threshold), y - 16, `threshold ${fmt.pct(threshold)}`, { "text-anchor": X(threshold) > W - 90 ? "end" : "middle", class: "label-ink" });
    (members || []).forEach((p, i) => {
      const c = el("circle", { cx: X(p), cy: y + 20, r: 4, fill: css("--muted"), stroke: css("--surface"), "stroke-width": 2 }, svg);
      const hit = el("circle", { class: "hit", cx: X(p), cy: y + 20, r: 8 }, svg);
      hover(hit, `<b>Model ${i + 1}</b><div class="row"><span>Probability</span><span>${fmt.pct(p)}</span></div>`);
      void c;
    });
    dot(svg, X(prob), y, prob >= threshold ? css("--s2") : css("--s1"), 7);
    const hit = el("circle", { class: "hit", cx: X(prob), cy: y, r: 11 }, svg);
    hover(hit, `<b>Ensemble</b><div class="row"><span>Probability</span><span>${fmt.pct(prob)}</span></div>`);
    text(svg, L, H - 2, "0%");
    text(svg, R, H - 2, "100%", { "text-anchor": "end" });
  }

  // ---------- confusion matrix (HTML grid, viridis by count) ----------
  function confusion(host, c) {
    const max = Math.max(1, c.tp, c.fp, c.tn, c.fn);
    const steps = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"];   // viridis, as in the paper figures
    const lum = (hex) => {
      const v = hex.replace("#", "");
      const ch = [0, 2, 4].map((i) => parseInt(v.slice(i, i + 2), 16) / 255)
        .map((c) => (c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)));
      return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];
    };
    const cell = (n, lab) => {
      const k = Math.min(4, Math.floor((n / max) * 4.999));
      const fill = steps[k];
      const ink = lum(fill) < 0.3 ? "#ffffff" : "#0b0b0b";
      return `<div class="c" style="background:${fill};color:${ink}"><strong class="num">${n}</strong><span>${lab}</span></div>`;
    };
    host.innerHTML = `<div class="confusion">
      <div class="h">True ↓ / Predicted →</div><div class="h top">Normal (not suspected)</div><div class="h top">Glaucoma (suspected)</div>
      <div class="h">Normal</div>${cell(c.tn, "true negative")}${cell(c.fp, "false positive")}
      <div class="h">Glaucoma</div>${cell(c.fn, "false negative")}${cell(c.tp, "true positive")}
    </div>`;
  }

  window.Charts = { histogram, ranked, scatter, roc, reliability, riskCoverage, scale, confusion };
})();
