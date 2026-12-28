// Shared: theme, API, formatting, tooltip, icons, model status polling.
(function () {
  "use strict";

  // ---------- theme: auto -> light -> dark (remembered per browser; storage failures are harmless) ----------
  const KEY = "fundus-ai-theme";
  function applyTheme(t) {
    if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
    else document.documentElement.removeAttribute("data-theme");
  }
  try { applyTheme(localStorage.getItem(KEY)); } catch (e) { /* ignore */ }
  function bindTheme() {
    const btn = document.getElementById("theme");
    if (!btn) return;
    const label = () => {
      const t = document.documentElement.getAttribute("data-theme");
      btn.querySelector("span").textContent = t === "dark" ? "Dark" : t === "light" ? "Light" : "Auto";
      btn.setAttribute("aria-label", `Colour theme: ${btn.querySelector("span").textContent}`);
    };
    label();
    btn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      const next = cur === null ? "light" : cur === "light" ? "dark" : null;
      applyTheme(next);
      try { next ? localStorage.setItem(KEY, next) : localStorage.removeItem(KEY); } catch (e) { /* ignore */ }
      label();
      window.dispatchEvent(new Event("themechange"));
    });
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => window.dispatchEvent(new Event("themechange")));
  }
  document.addEventListener("DOMContentLoaded", bindTheme);

  // ---------- formatting ----------
  const bad = (x) => x === null || x === undefined || Number.isNaN(x);
  const fmt = {
    p: (x, d = 3) => (bad(x) ? "–" : Number(x).toFixed(d)),
    pct: (x, d = 1) => (bad(x) ? "–" : (100 * x).toFixed(d) + "%"),
    int: (x) => (bad(x) ? "–" : Number(x).toLocaleString()),
    secs: (s) => {
      if (bad(s)) return "–";
      s = Math.max(0, Math.round(s));
      return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
    },
    bytes: (b) => (b < 1024 * 1024 ? `${Math.max(1, Math.round(b / 1024))} KB` : `${(b / 1024 / 1024).toFixed(1)} MB`),
  };
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // ---------- API ----------
  async function api(url, opts) {
    const r = await fetch(url, opts);
    let body = null;
    try { body = await r.json(); } catch (e) { /* non-JSON */ }
    if (!r.ok) throw new Error((body && (body.error || body.detail)) || `Request failed (${r.status})`);
    return body;
  }

  // ---------- icons (inline, stroke = currentColor) ----------
  const P = (d, extra = "") => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"${extra}>${d}</svg>`;
  const icon = {
    upload: P('<path d="M12 16V4"/><path d="M7 9l5-5 5 5"/><path d="M4 16v2.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V16"/>'),
    folder: P('<path d="M3.5 7.5A1.5 1.5 0 0 1 5 6h4l2 2h8a1.5 1.5 0 0 1 1.5 1.5v8A1.5 1.5 0 0 1 19 19H5a1.5 1.5 0 0 1-1.5-1.5z"/>'),
    x: P('<path d="M6 6l12 12M18 6L6 18"/>'),
    alert: P('<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5"/><circle cx="12" cy="16.3" r=".6" fill="currentColor"/>'),
    check: P('<circle cx="12" cy="12" r="9"/><path d="M8 12.3l2.7 2.7L16.2 9.5"/>'),
    tick: P('<path d="M5 12.5l4.2 4.2L19 7"/>'),
    info: P('<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5"/><circle cx="12" cy="7.8" r=".6" fill="currentColor"/>'),
    back: P('<path d="M15 6l-6 6 6 6"/>'),
    download: P('<path d="M12 4v11"/><path d="M7 10.5l5 5 5-5"/><path d="M5 20h14"/>'),
    search: P('<circle cx="11" cy="11" r="6.5"/><path d="M16 16l4 4"/>'),
    theme: P('<circle cx="12" cy="12" r="8.5"/><path d="M12 3.5v17" /><path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="currentColor" stroke="none"/>'),
    shield: P('<path d="M12 3l7.5 3v5.5c0 4.5-3.2 8.2-7.5 9.5-4.3-1.3-7.5-5-7.5-9.5V6z"/>'),
  };

  // ---------- tooltip ----------
  let tip = null;
  function showTip(html, ev) {
    if (!tip) { tip = document.createElement("div"); tip.className = "tooltip"; tip.setAttribute("role", "status"); document.body.appendChild(tip); }
    tip.innerHTML = html; tip.classList.add("on"); moveTip(ev);
  }
  function moveTip(ev) {
    if (!tip) return;
    const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + w > window.innerWidth - 8) x = ev.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = ev.clientY - h - pad;
    tip.style.left = `${x}px`; tip.style.top = `${y}px`;
  }
  function hideTip() { if (tip) tip.classList.remove("on"); }

  // ---------- model status polling ----------
  const listeners = [];
  let last = null;
  function onStatus(fn) { listeners.push(fn); if (last) fn(last); }
  async function poll() {
    try {
      last = await api("/api/status");
      listeners.forEach((fn) => fn(last));
      if (last.state === "loading" || last.state === "idle") setTimeout(poll, 700);
    } catch (e) {
      last = { state: "offline", message: "The local server is not reachable." };
      listeners.forEach((fn) => fn(last));
      setTimeout(poll, 2500);
    }
  }
  document.addEventListener("DOMContentLoaded", poll);

  // human description of the runtime actually used
  function runtimeText(s) {
    if (!s || !s.runtime) return "";
    const r = s.runtime;
    if (s.architecture === "vmamba_t") {
      if (r.selective_scan === "cuda_oflex") return "CUDA kernels (selective scan" + (r.cross_scan === "triton" ? " + Triton cross-scan)" : ")");
      return r.selective_scan === "torch_chunked" ? "VMamba PyTorch operators, chunked scan" : "VMamba PyTorch reference operators";
    }
    return r.implementation || "";
  }

  window.FGS = { fmt, esc, api, icon, showTip, moveTip, hideTip, onStatus, status: () => last, runtimeText };
})();
