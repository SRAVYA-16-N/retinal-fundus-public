// About & model page: fills model facts, research performance and runtime diagnostics from /api/status.
(function () {
  "use strict";
  const { fmt, esc, icon, onStatus, runtimeText } = window.FGS;
  const $ = (id) => document.getElementById(id);
  document.querySelectorAll("[data-icon]").forEach((n) => { n.insertAdjacentHTML("afterbegin", icon[n.dataset.icon] || ""); });

  const DATASETS = {
    chaksu: ["Chaksu (development)", "Whole retina"],
    papila: ["PAPILA", "Whole retina"],
    acrima: ["ACRIMA", "Optic-disc crop"],
    rimone_dl: ["RIM-ONE DL", "Optic-disc crop"],
  };
  const fact = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`;

  onStatus((s) => {
    if (s.state === "offline") { $("diag").innerHTML = `<dt>State</dt><dd>${esc(s.message)}</dd>`; return; }
    const research = s.is_research_model;
    $("model-hint").textContent = research ? "research model" : "development fallback";
    const fb = $("fallback-note");
    fb.classList.toggle("hidden", research);
    if (!research) fb.innerHTML = `${icon.info}<span>${esc(s.label)} is selected explicitly (<span class="mono">MODEL_BACKEND=${esc(s.backend)}</span>). It is a comparison model from the study, not the primary VMamba model.</span>`;
    $("facts").innerHTML = [
      fact("Model", esc(s.label)),
      fact("Task", "Binary glaucoma suspicion screening from a colour fundus photograph"),
      fact("Training data", "Chaksu (whole-retina, three cameras)"),
      fact("Output", `${esc(s.labels[0])} / ${esc(s.labels[1])}, with a probability`),
      fact("Decision threshold", `<span class="num">${fmt.pct(s.threshold, 2)}</span> <span class="muted">(raw ${fmt.p(s.threshold_raw, 4)})</span>`),
      fact("Temperature", `<span class="num">${fmt.p(s.temperature, 4)}</span>`),
      fact("Ensemble", `${s.members} checkpoints (seeds), mean probability`),
      fact("Input", "384 × 384, ImageNet normalisation"),
      fact("Explainability", `Grad-CAM, checkpoint ${((s.explainability && s.explainability.member_index) || 0) + 1}`),
    ].join("");
    if (s.architecture === "vmamba_t") $("cam-layer").textContent = "layers[-1]";

    const perf = s.performance || {};
    const keys = Object.keys(DATASETS).filter((k) => perf[k]);
    $("perf").innerHTML = keys.length ? keys.map((k) => {
      const p = perf[k], [name, type] = DATASETS[k];
      return `<tr><td>${name}</td><td>${type}</td><td class="num">${p.n}</td><td class="num">${p.positives}</td>
        <td class="num">${fmt.p(p.auc)} <span class="muted">(${fmt.p(p.ci[0])}–${fmt.p(p.ci[1])})</span></td>
        <td class="num">${fmt.pct(p.sensitivity)}</td><td class="num">${fmt.pct(p.specificity)}</td></tr>`;
    }).join("") : `<tr><td colspan="7" class="muted">No research results recorded for this model.</td></tr>`;
    if (s.calibration_source) $("perf-src").textContent = s.calibration_source;

    const c = s.cuda || {};
    const gpus = (c.gpus || []).map((g) => esc(typeof g === "string" ? g : g.name || JSON.stringify(g))).join(", ");
    $("diag").innerHTML = `
      <dt>State</dt><dd>${esc(s.state)}${s.message ? ` — ${esc(s.message)}` : ""}${s.load_seconds ? ` <span class="muted">(loaded in ${fmt.secs(s.load_seconds)})</span>` : ""}</dd>
      <dt>Backend</dt><dd><span class="mono">${esc(s.backend)}</span> · ${esc(s.label)} · ${research ? "research model" : "development fallback"}</dd>
      <dt>Device</dt><dd>${esc((s.device || "").toUpperCase())}</dd>
      <dt>Runtime</dt><dd>${esc(runtimeText(s) || "–")}${s.runtime && s.runtime.selective_scan ? `<br><span class="muted small">selective scan <span class="mono">${esc(s.runtime.selective_scan)}</span> · cross-scan <span class="mono">${esc(s.runtime.cross_scan)}</span> · constructor <span class="mono">${esc(s.runtime.constructor || "")}</span></span>` : ""}</dd>
      <dt>Precision</dt><dd>${s.device === "cuda" ? "fp16 autocast (as in the research runs)" : "fp32"}</dd>
      <dt>Checkpoints</dt><dd>${s.loaded} of ${s.members} loaded</dd>
      <dt>PyTorch</dt><dd class="mono">${esc(c.torch || "–")}${c.torch_cuda_build ? ` · CUDA build ${esc(c.torch_cuda_build)}` : " · CPU-only build"}</dd>
      <dt>CUDA available</dt><dd>${c.cuda_available ? `Yes${gpus ? ` — ${gpus}` : ""}` : "No"}</dd>`;

    const mi = s.member_info || [];
    if (mi.length) $("ckpts").innerHTML = mi.map((m, i) => `<tr><td class="num">${i + 1}</td><td class="mono">${esc(m.run)}</td>
      <td class="num">${m.seed ?? "–"}</td><td class="num">${m.epoch ?? "–"}</td><td class="num">${fmt.int(m.parameters)}</td>
      <td class="mono" title="${esc(m.sha256 || "")}">${esc((m.sha256 || "").slice(0, 12))}${m.sha256 ? "…" : ""}</td></tr>`).join("");

    const eq = s.cpu_equivalence;
    $("equiv").innerHTML = s.architecture !== "vmamba_t" ? "" : eq ? `
      <h3 style="font-size:14px;margin:20px 0 8px">CPU path verification</h3>
      <p class="small ink2" style="margin:0 0 10px">${esc(eq.purpose || "")}</p>
      <dl class="kv">
        <dt>Images</dt><dd>${eq.images} · ${esc(eq.split)}</dd>
        <dt>Max |Δ probability|</dt><dd class="num">${fmt.p(eq.max_abs_diff, 5)} per checkpoint · ${fmt.p(eq.ensemble_max_abs_diff, 5)} ensemble</dd>
        <dt>Mean |Δ probability|</dt><dd class="num">${fmt.p(eq.mean_abs_diff, 6)}</dd>
        <dt>Decision agreement</dt><dd class="num">${fmt.pct(eq.decision_agreement, 2)} (${eq.decisions_changed} changed)</dd>
        <dt>Validation AUC</dt><dd class="num">CPU ${fmt.p(eq.val_auc_cpu, 4)} · saved GPU ${fmt.p(eq.val_auc_gpu_saved, 4)}</dd>
        <dt>Run</dt><dd>${esc(eq.date || "")} · ${fmt.secs(eq.seconds)}</dd>
      </dl>` : `<div class="notice" style="margin-top:16px">${icon.info}<span>No CPU verification report yet. Run <span class="mono">python scripts/verify_vmamba_cpu.py</span> to compare CPU outputs with the saved GPU validation predictions.</span></div>`;
  });
})();
