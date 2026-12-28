// Fundus AI — one screening workflow: upload -> analyze -> single-image analysis (1 image) or batch dashboard (many).
(function () {
  "use strict";
  const { api, fmt, esc, icon, onStatus, runtimeText } = window.FGS;
  const $ = (id) => document.getElementById(id);
  const ALLOWED = /\.(jpe?g|png)$/i;

  const state = {
    files: [],            // {id, file, name, size, url, w, h, status: "ready"|"bad", reason}
    model: null,          // last /api/status
    job: null,            // last /api/jobs/<id>
    jobId: null,
    sort: { key: "prob", dir: -1 },
    filter: "all",
    query: "",
  };
  let fileSeq = 0;

  // ------------------------------------------------------------ icons in static markup
  document.querySelectorAll("[data-icon]").forEach((n) => { n.insertAdjacentHTML("afterbegin", icon[n.dataset.icon] || ""); });

  // ------------------------------------------------------------ model status
  onStatus((s) => {
    state.model = s;
    const box = $("model-state"), title = $("ms-title"), sub = $("ms-sub");
    box.classList.remove("ready", "loading", "bad");
    const wrap = $("loading-steps-wrap");
    if (s.state === "ready") {
      box.classList.add("ready");
      title.textContent = `${s.label} ready`;
      sub.textContent = `${s.loaded} checkpoints · ${s.device.toUpperCase()} · ${runtimeText(s)}`;
      wrap.classList.add("hidden");
    } else if (s.state === "loading" || s.state === "idle") {
      box.classList.add("loading");
      title.textContent = "Loading screening model…";
      sub.textContent = s.label ? `${s.label} · ${s.device ? s.device.toUpperCase() : ""}` : "Starting";
      wrap.classList.remove("hidden");
      const stages = s.stages || [], k = s.stage || 0;
      $("loading-steps").innerHTML = stages.map((name, i) => {
        const n = i + 1, cls = n < k ? "done" : n === k ? "active" : "";
        const ic = n < k ? icon.tick : n === k ? '<span class="spinner"></span>' : '<span class="pending-dot"></span>';
        const count = n === 2 && k >= 2 ? `<span class="count">${s.loaded} / ${s.members}</span>` : "<span></span>";
        return `<li class="step ${cls}"><span class="ic">${ic}</span><span>${esc(name.replace("model runtime", (s.label || "model") + " runtime"))}</span>${count}</li>`;
      }).join("");
    } else {
      box.classList.add("bad");
      title.textContent = s.state === "offline" ? "Server not reachable" : `${s.label || "Model"} is not available on this machine`;
      sub.textContent = s.message || "";
      wrap.classList.add("hidden");
    }
    if (s.label) {
      const step = document.querySelector("#howto div:nth-child(2) span:last-child");
      if (step && s.state !== "offline") step.textContent = `${s.is_research_model ? "The" : "The development fallback"} ${s.label} ensemble (${s.members} checkpoints) estimates the probability of expert-labelled glaucoma suspicion.`;
      $("footer-model").textContent = s.state === "ready" ? `${s.label} · ${s.device.toUpperCase()}${s.is_research_model ? "" : " · development fallback"}` : "";
    }
    if (s.limits) document.querySelectorAll("[data-limit]").forEach((n) => { n.textContent = s.limits[n.dataset.limit]; });
    syncAnalyze();
  });

  // ------------------------------------------------------------ file intake
  const drop = $("drop");
  drop.addEventListener("click", (e) => { if (!e.target.closest("button")) $("pick-files").click(); });
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("pick-files").click(); } });
  $("btn-folder").addEventListener("click", (e) => { e.stopPropagation(); $("pick-folder").click(); });
  $("pick-files").addEventListener("change", (e) => { addFiles([...e.target.files]); e.target.value = ""; });
  $("pick-folder").addEventListener("change", (e) => { addFiles([...e.target.files]); e.target.value = ""; });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => addFiles([...e.dataTransfer.files]));
  $("clear-files").addEventListener("click", () => { state.files.forEach((f) => f.url && URL.revokeObjectURL(f.url)); state.files = []; renderFiles(); });

  function addFiles(list) {
    const lim = (state.model && state.model.limits) || { max_file_mb: 40, max_batch_files: 500 };
    const seen = new Set(state.files.map((f) => f.name + ":" + f.size));
    list.forEach((file) => {
      const name = file.webkitRelativePath || file.name;
      if (seen.has(name + ":" + file.size)) return;
      seen.add(name + ":" + file.size);
      const item = { id: ++fileSeq, file, name, size: file.size, status: "ready", reason: "" };
      if (!ALLOWED.test(file.name)) { item.status = "bad"; item.reason = "Unsupported file type"; }
      else if (file.size > lim.max_file_mb * 1024 * 1024) { item.status = "bad"; item.reason = `Larger than ${lim.max_file_mb} MB`; }
      else {
        item.url = URL.createObjectURL(file);
        const img = new Image();
        img.onload = () => { item.w = img.naturalWidth; item.h = img.naturalHeight; renderFiles(); };
        img.onerror = () => { item.status = "bad"; item.reason = "Not a readable image"; renderFiles(); };
        img.src = item.url;
      }
      state.files.push(item);
    });
    renderFiles();
  }

  function renderFiles() {
    const ok = state.files.filter((f) => f.status === "ready");
    $("filebar").classList.toggle("hidden", !state.files.length);
    $("drop").classList.toggle("compact", state.files.length > 0);
    $("howto").classList.toggle("hidden", state.files.length > 0);
    const bad = state.files.length - ok.length;
    $("file-count").textContent = `${ok.length} image${ok.length === 1 ? "" : "s"} ready` + (bad ? ` · ${bad} cannot be used` : "");
    const shown = state.files.slice(0, 120);
    $("files").innerHTML = shown.map((f) => `
      <div class="file${f.status === "bad" ? " invalid" : ""}">
        ${f.url && f.status !== "bad" ? `<img src="${f.url}" alt="">` : `<span class="ph"></span>`}
        <div style="min-width:0">
          <div class="name" title="${esc(f.name)}">${esc(f.name)}</div>
          <div class="meta">${f.status === "bad" ? `<span class="bad">${esc(f.reason)}</span>`
            : `<span class="ok">${icon.tick.replace("<svg", '<svg width="13" height="13"')}</span>${f.w ? `${f.w} × ${f.h}` : "reading…"} · ${fmt.bytes(f.size)}`}</div>
        </div>
        <button type="button" data-remove="${f.id}" aria-label="Remove ${esc(f.name)}">${icon.x}</button>
      </div>`).join("") + (state.files.length > shown.length ? `<div class="file"><span class="ph"></span><div class="meta">+ ${state.files.length - shown.length} more</div></div>` : "");
    syncAnalyze();
  }
  $("files").addEventListener("click", (e) => {
    const b = e.target.closest("[data-remove]");
    if (!b) return;
    const i = state.files.findIndex((f) => f.id === Number(b.dataset.remove));
    if (i >= 0) { if (state.files[i].url) URL.revokeObjectURL(state.files[i].url); state.files.splice(i, 1); renderFiles(); }
  });

  // ------------------------------------------------------------ settings
  document.querySelectorAll("input[name=image_type]").forEach((r) => r.addEventListener("change", () => {
    $("crop-note").classList.toggle("hidden", imageType() !== "crop");
  }));
  const imageType = () => document.querySelector("input[name=image_type]:checked").value;
  $("opt-labels").addEventListener("change", () => $("clear-labels").classList.toggle("hidden", !$("opt-labels").files.length));
  $("clear-labels").addEventListener("click", () => { $("opt-labels").value = ""; $("clear-labels").classList.add("hidden"); });

  function syncAnalyze() {
    const n = state.files.filter((f) => f.status === "ready").length;
    const ready = state.model && state.model.state === "ready";
    const btn = $("analyze");
    btn.disabled = !(n && ready);
    btn.textContent = !ready && state.model && state.model.state !== "loading" && state.model.state !== "idle" ? "Model unavailable"
      : n === 0 ? "Analyze images" : n === 1 ? "Analyze image" : `Analyze ${n} images`;
  }

  function runError(msg) { $("run-error").innerHTML = msg ? `<div class="notice error" style="margin-top:12px">${icon.alert}<span>${esc(msg)}</span></div>` : ""; }

  // ------------------------------------------------------------ submit
  $("analyze").addEventListener("click", async () => {
    const ok = state.files.filter((f) => f.status === "ready");
    if (!ok.length) return;
    runError("");
    const fd = new FormData();
    ok.forEach((f) => fd.append("files", f.file, f.name));
    fd.append("image_type", imageType());
    fd.append("quick", $("opt-quick").checked);
    fd.append("explain", $("opt-explain").checked);
    if ($("opt-labels").files[0]) fd.append("labels", $("opt-labels").files[0]);
    show("progress");
    renderProgress({ mode: ok.length === 1 ? "single" : "batch", state: "uploading", total: ok.length, done: 0, explain: ok.length === 1 && $("opt-explain").checked });
    try {
      const r = await api("/api/analyze", { method: "POST", body: fd });
      state.jobId = r.job;
      history.pushState({ job: r.job }, "", `/?analysis=${r.job}`);
      poll(r.job);
    } catch (e) {
      show("upload");
      runError(e.message);
    }
  });

  async function poll(id) {
    let j;
    try { j = await api(`/api/jobs/${id}`); } catch (e) { show("upload"); runError(e.message); return; }
    if (state.jobId !== id) return;
    state.job = j;
    if (j.state === "done") {
      if (!state.model || !state.model.label) { setTimeout(() => poll(id), 200); return; }   // results quote the model; wait for /api/status
      if (j.mode === "single") renderSingleView(j); else renderBatchView(j);
      return;
    }
    if (j.state === "failed") { show("upload"); runError(j.error || "The analysis failed."); return; }
    renderProgress(j);
    setTimeout(() => poll(id), 600);
  }

  // ------------------------------------------------------------ progress
  function renderProgress(j) {
    const total = j.total, done = j.done || 0;
    $("pg-eyebrow").textContent = j.mode === "single" ? "Single image" : `Batch · ${total} images`;
    $("pg-title").textContent = j.state === "uploading" ? "Uploading images…" : j.state === "queued" ? (j.ahead ? `Queued — ${j.ahead} analysis${j.ahead === 1 ? "" : "es"} ahead of this one…` : "Starting…") : "Analyzing images…";
    const steps = [];
    const infDone = j.phase === "explain" || j.phase === "done";
    const infActive = j.state === "running" && j.phase === "inference";
    steps.push(step("Running model inference", infDone ? "done" : infActive ? "active" : "", `${done} / ${total}`,
      infActive || infDone ? (100 * done) / total : 0, j.state === "uploading"));
    if (j.mode === "single" && (j.explain || j.explain_state === "pending" || j.explain_state === "running")) {
      steps.push(step("Generating attention map (Grad-CAM)", j.phase === "explain" ? "active" : "", "", null, j.phase === "explain"));
    }
    $("pg-steps").innerHTML = steps.join("");
    const eta = j.eta_s ? ` Estimated time remaining: ${fmt.secs(j.eta_s)}.` : "";
    const queued = j.state === "queued" && j.ahead ? " Analyses run one at a time; this one starts automatically when the one ahead finishes." : "";
    $("pg-note").textContent = `Results appear here automatically.${queued}${eta}`;
  }
  function step(label, cls, count, pct, indeterminate) {
    const ic = cls === "done" ? icon.tick : cls === "active" || indeterminate ? '<span class="spinner"></span>' : '<span class="pending-dot"></span>';
    const bar = pct === null ? (indeterminate ? '<div class="bar indeterminate"><i></i></div>' : "")
      : `<div class="bar${indeterminate ? " indeterminate" : ""}"><i style="width:${indeterminate ? 35 : pct.toFixed(1)}%"></i></div>`;
    return `<li class="step ${cls}"><span class="ic">${ic}</span><span>${label}</span><span class="count">${count}</span>${bar ? `<span></span>${bar}` : ""}</li>`;
  }

  // ------------------------------------------------------------ views
  function show(view) {
    ["upload", "progress", "single", "batch"].forEach((v) => $(`view-${v}`).classList.toggle("hidden", v !== view));
    window.scrollTo({ top: 0 });
  }
  function newAnalysis() {
    state.jobId = null; state.job = null;
    history.pushState({}, "", "/");
    closeDrawer();
    show("upload");
  }
  window.addEventListener("popstate", () => {
    const id = new URLSearchParams(location.search).get("analysis");
    if (id) { state.jobId = id; show("progress"); poll(id); } else { state.jobId = null; show("upload"); }
  });

  function toolbar(title, crumb, extra = "") {
    return `<div class="toolbar"><div class="left">
        <button class="btn secondary" type="button" data-action="new">${icon.back}New analysis</button>
        <div><h1>${title}</h1><div class="crumb">${crumb}</div></div></div>
      <div class="right">${extra}</div></div>`;
  }
  const threshold = () => (state.model ? state.model.threshold : null);
  const modelLine = () => (state.model ? `${state.model.label}${state.model.is_research_model ? "" : " (development fallback)"} · ${state.model.device.toUpperCase()}` : "");

  // ------------------------------------------------------------ single
  function renderSingleView(j) {
    const r = j.rows[0];
    const el = $("view-single");
    if (r.error) {
      el.innerHTML = toolbar("Single image", esc(r.name)) + `<div class="card card-pad"><div class="notice error">${icon.alert}<span>This image could not be analyzed: ${esc(r.error)}</span></div></div>`;
    } else {
      el.innerHTML = toolbar("Single image", `${esc(r.name)} · ${j.image_type === "crop" ? "Optic-disc crop" : "Whole retina"} · ${modelLine()}`,
        `<a class="btn secondary" href="/api/jobs/${j.id}/results.csv">${icon.download}Export CSV</a>`) +
        resultHTML(r, j, j.detail || {}, { explainState: j.explain_state, labelled: r.label });
    }
    show("single");   // visible first: charts size themselves to their container
    if (!r.error) drawScales(el, r);
  }

  function resultHTML(r, j, det, opts) {
    const pos = r.suspected, t = threshold();
    const n = r.members_used, votes = r.votes;
    const agreeCount = pos ? votes : n - votes;
    const segs = Array.from({ length: n }, (_, i) => {
      const memberPos = r.members[i] >= t;
      return `<i class="${memberPos ? "on-pos" : "on-neg"}" title="Model ${i + 1}: ${fmt.pct(r.members[i])}"></i>`;
    }).join("");
    const relation = pos ? "The predicted probability is above the configured decision threshold." : "The predicted probability is below the configured decision threshold.";
    const near = r.margin < 0.5 ? " It lies close to the threshold, so a small change in the photograph could change the result." : "";
    const members = r.members.map((p, i) => `<div class="member"><span class="muted">Model ${i + 1}</span>
        <span class="track"><i style="width:${(100 * p).toFixed(1)}%;background:${p >= t ? "var(--s2)" : "var(--s1)"}"></i><b style="left:${(100 * t).toFixed(1)}%"></b></span>
        <span class="v">${fmt.pct(p)}</span></div>`).join("");
    const camCell = det.cam ? `<img src="${det.cam}" alt="Grad-CAM attention map">`
      : opts.explainState === "pending" || opts.explainState === "running" ? `<div class="loading"><span class="spinner"></span>Generating…</div>`
      : `<div class="loading">${opts.explainState === "skipped" ? "Not generated" : esc(det.explain_error || "Not available")}<br>${opts.allowGenerate ? `<button class="btn secondary" type="button" data-action="explain" style="margin-top:8px">Generate</button>` : ""}</div>`;
    const fovText = j.image_type === "crop" ? "Not applied (optic-disc crop)" : r.fov_status === "ok" ? "Retinal field found and masked" : "Retinal field not found — whole image used";
    const notes = [];
    if (j.image_type === "crop") notes.push(`<div class="notice warn">${icon.info}<span>Optic-disc crop performance was lower in the research evaluation. Results should therefore be interpreted cautiously.</span></div>`);
    if (j.image_type === "full" && r.fov_status !== "ok") notes.push(`<div class="notice warn">${icon.info}<span>The retinal field could not be located, so the whole image was used. If this is an optic-disc crop, re-run with that image type.</span></div>`);
    if (r.members_used === 1) notes.push(`<div class="notice">${icon.info}<span>Quick mode used one checkpoint; the threshold was set for the five-checkpoint ensemble, so this result is approximate.</span></div>`);
    return `<div class="single">
      <div class="card result ${pos ? "pos" : "neg"}">
        <div class="result-top"><div class="eyebrow">Screening result</div>
          <div class="verdict">${pos ? icon.alert : icon.check}<h2>${pos ? "Glaucoma suspected" : "Glaucoma not suspected"}</h2></div></div>
        <div class="figures">
          <div><div class="fig-label">Probability</div><div class="fig-value num">${fmt.pct(r.prob)}</div></div>
          <div><div class="fig-label">Decision threshold</div><div class="fig-value sm num">${fmt.pct(t)}</div></div>
        </div>
        <div class="scale-wrap"><div class="chart" data-scale></div></div>
        <div class="relation">${relation}${near}</div>
        <div class="block">
          <div class="block-title"><b>Ensemble agreement</b><span class="num">${agreeCount} / ${n} model${n === 1 ? "" : "s"}</span></div>
          <div class="agree">${segs}</div>
          <div class="agree-legend">${n > 1 ? `${agreeCount} of ${n} checkpoints individually agree with this result.` : "Single checkpoint (quick mode)."}</div>
          ${n > 1 ? `<details class="more" style="margin-top:12px"><summary>View individual model predictions</summary><div class="members">${members}</div></details>` : ""}
        </div>
        <div class="block"><dl class="kv">
          <dt>Image</dt><dd>${esc(r.name)}</dd>
          <dt>Dimensions</dt><dd class="num">${r.width} × ${r.height}</dd>
          <dt>Image type</dt><dd>${j.image_type === "crop" ? "Optic-disc crop" : "Whole retina"}</dd>
          <dt>Field of view</dt><dd>${fovText}</dd>
          <dt>Model</dt><dd>${esc(modelLine())}</dd>
          ${opts.labelled !== null && opts.labelled !== undefined ? `<dt>Your label</dt><dd>${opts.labelled ? "Glaucoma" : "Normal"}</dd>` : ""}
          <dt>Inference time</dt><dd class="num">${fmt.p(r.seconds, 1)} s</dd>
        </dl></div>
        <div class="result-foot"><span class="disclaimer">${icon.shield}Research screening tool — not a clinical diagnosis.</span></div>
      </div>
      <div style="display:grid;gap:20px;align-content:start">
        <div class="card attention">
          <div class="card-head"><h2>Model attention</h2><span class="hint">Grad-CAM · checkpoint 1</span></div>
          <div class="card-body">
            <div class="imgs">
              <figure class="imgcard"><div class="frame">${det.original ? `<img src="${det.original}" alt="Original photograph">` : ""}</div><figcaption><b>Original</b><span class="num">${r.width} × ${r.height}</span></figcaption></figure>
              <figure class="imgcard"><div class="frame">${det.preview ? `<img src="${det.preview}" alt="Model input">` : ""}</div><figcaption><b>Model input</b><span>384 × 384 after preprocessing</span></figcaption></figure>
              <figure class="imgcard"><div class="frame" data-cam>${camCell}</div><figcaption><b>Attention map</b><span>Regions contributing to the output</span></figcaption></figure>
            </div>
            <div class="cam-scale"><span>Lower</span><i></i><span>Higher contribution</span></div>
            <p class="small ink2" style="margin:14px 0 0">The map highlights image regions that increased the model's glaucoma-suspicion output (Grad-CAM, a post-hoc method). It is not a clinical segmentation and does not show how a clinician would assess the image. <a href="/about#explainability">How the map is made</a></p>
          </div>
        </div>
        ${notes.length ? `<div style="display:grid;gap:10px">${notes.join("")}</div>` : ""}
      </div>
    </div>`;
  }

  function drawScales(root, r) {
    root.querySelectorAll("[data-scale]").forEach((n) => Charts.scale(n, r.prob, threshold(), r.members_used > 1 ? r.members : []));
  }

  // ------------------------------------------------------------ batch
  // Display filters only; they never change a decision. "Near threshold" = within 0.5 log-odds of the threshold;
  // "high model disagreement" = the checkpoints do not all fall on the same side of the threshold.
  const HIGH_PROB = 0.75;
  const isNear = (r) => r.margin < 0.5;
  const isSplit = (r) => r.members_used > 1 && r.votes > 0 && r.votes < r.members_used;
  const FILTERS = [
    ["all", "All", () => true],
    ["pos", "Suspected", (r) => r.suspected === true],
    ["neg", "Not suspected", (r) => r.suspected === false],
    ["high", "High probability", (r) => r.error === null && r.prob >= HIGH_PROB],
    ["near", "Near threshold", (r) => r.error === null && isNear(r)],
    ["split", "High model disagreement", (r) => r.error === null && isSplit(r)],
  ];

  function renderBatchView(j) {
    const s = j.summary, el = $("view-batch");
    const ok = j.rows.filter((r) => r.error === null);
    const neg = ok.length - s.n_suspected;
    const extra = `<a class="btn secondary" href="/api/jobs/${j.id}/results.csv">${icon.download}Export results CSV</a>`;
    el.innerHTML = toolbar("Batch results", `${j.total} images · ${j.image_type === "crop" ? "Optic-disc crop" : "Whole retina"} · ${modelLine()} · ${fmt.secs(j.elapsed_s)}`, extra) +
      (j.image_type === "crop" ? `<div class="notice warn" style="margin-bottom:16px">${icon.info}<span>Optic-disc crop performance was lower in the research evaluation. Results should therefore be interpreted cautiously.</span></div>` : "") +
      (j.quick ? `<div class="notice" style="margin-bottom:16px">${icon.info}<span>Quick mode: one checkpoint per image. The threshold was set for the five-checkpoint ensemble, so results are approximate.</span></div>` : "") +
      (s.n_errors ? `<div class="notice error" style="margin-bottom:16px">${icon.alert}<span>${s.n_errors} file${s.n_errors === 1 ? "" : "s"} could not be analyzed (listed in the table).</span></div>` : "") +
      `<div class="tiles">
        <div class="card tile"><div class="label">Images analyzed</div><div class="value num">${fmt.int(s.n_scored)}</div><div class="sub">of ${fmt.int(s.n_files)} uploaded</div></div>
        <div class="card tile"><div class="label"><i style="background:var(--s2)"></i>Suspected</div><div class="value num">${fmt.int(s.n_suspected)}</div><div class="sub">${s.n_scored ? fmt.pct(s.n_suspected / s.n_scored) : "–"} of analyzed</div></div>
        <div class="card tile"><div class="label"><i style="background:var(--s1)"></i>Not suspected</div><div class="value num">${fmt.int(neg)}</div><div class="sub">${s.n_scored ? fmt.pct(neg / s.n_scored) : "–"} of analyzed</div></div>
        <div class="card tile"><div class="label">Mean probability</div><div class="value num">${fmt.pct(s.mean_prob)}</div><div class="sub">threshold ${fmt.pct(s.threshold)}</div></div>
      </div>
      <div class="grid2">
        <div class="card"><div class="card-head"><h2>Probability distribution</h2><span class="hint">threshold fixed on research validation data</span></div><div class="card-body">
          <div class="legend"><span><i style="background:var(--s1)"></i>Not suspected</span><span><i style="background:var(--s2)"></i>Suspected</span></div>
          <div class="chart" id="c-hist"></div></div></div>
        <div class="card"><div class="card-head"><h2>All images by probability</h2></div><div class="card-body">
          <div class="legend"><span><i style="background:var(--s1)"></i>Not suspected</span><span><i style="background:var(--s2)"></i>Suspected</span></div>
          <div class="chart" id="c-rank"></div></div></div>
      </div>
      <div class="card" id="examples-card"><div class="card-head"><h2>Example images</h2><span class="hint">model input after preprocessing · select an image for its full analysis</span></div>
        <div class="card-body" id="examples"></div></div>
      <div class="card" id="results-card">
        <div class="card-head"><h2>Results</h2><span class="hint">Select a row to see the full analysis and attention map</span></div>
        <div class="table-tools">
          <div class="chips" id="chips" role="group" aria-label="Filter results"></div>
          <label class="search"><span class="sr-only">Search by file name</span>${icon.search}<input type="search" id="q" placeholder="Search file name" value="${esc(state.query)}"></label>
        </div>
        <div class="table-wrap"><table>
          <thead><tr>
            <th><button data-sort="name">Image</button></th>
            <th><button data-sort="prob">Probability</button></th>
            <th><button data-sort="suspected">Prediction</button></th>
            <th><button data-sort="margin_signed">Threshold relation</button></th>
            <th><button data-sort="agree">Ensemble agreement</button></th>
            ${j.labels_matched ? '<th><button data-sort="label">Your label</button></th>' : ""}
          </tr></thead>
          <tbody id="rows"></tbody>
        </table></div>
      </div>
      <div id="evaluation"></div>`;
    j.rows.forEach((r) => {
      if (r.error === null) {
        r.margin_signed = r.suspected ? r.margin : -r.margin;
        r.agree = (r.suspected ? r.votes : r.members_used - r.votes) / r.members_used;
      }
    });
    show("batch");    // visible first: charts size themselves to their container
    renderEvaluation(j);   // creates the evaluation chart containers that drawBatchCharts fills
    drawBatchCharts();
    renderExamples(j);
    renderChips();
    renderRows();
    el.querySelectorAll("th button[data-sort]").forEach((b) => b.addEventListener("click", () => {
      const k = b.dataset.sort;
      state.sort = { key: k, dir: state.sort.key === k ? -state.sort.dir : k === "name" ? 1 : -1 };
      renderRows();
    }));
    $("q").addEventListener("input", (e) => { state.query = e.target.value; renderRows(); });
  }

  function drawBatchCharts() {
    const j = state.job;
    if (!j || j.mode !== "batch" || j.state !== "done") return;
    const ok = j.rows.filter((r) => r.error === null);
    Charts.histogram($("c-hist"), j.summary.histogram, j.summary.threshold, ok);
    Charts.ranked($("c-rank"), ok, j.summary.threshold);
    const L = j.summary.labels;
    if (L && L.auc !== undefined && L.auc !== null) {
      Charts.roc($("c-roc"), L.roc, L.at_threshold);
      Charts.reliability($("c-rel"), L.reliability, L.reliability_raw);
      Charts.riskCoverage($("c-rc"), L.risk_coverage);
    }
    if (L && L.at_threshold && L.at_threshold.confusion && $("c-conf")) Charts.confusion($("c-conf"), L.at_threshold.confusion);
  }

  // Paper Fig. 3 format: images grouped by result, titled "<name> — <result>". Ordered by probability, not curated.
  function renderExamples(j) {
    const ok = j.rows.filter((r) => r.error === null);
    const pos = ok.filter((r) => r.suspected).sort((a, b) => b.prob - a.prob).slice(0, 6);
    const neg = ok.filter((r) => !r.suspected).sort((a, b) => a.prob - b.prob).slice(0, 6);
    const fig = (r) => `<figure data-row="${r.index}" tabindex="0"><img src="${r.thumb}" alt="${esc(r.name)}" loading="lazy">
      <figcaption><b>${r.suspected ? "Glaucoma suspected" : "Not suspected"} — ${fmt.pct(r.prob)}</b>${esc(r.name)}</figcaption></figure>`;
    const group = (title, list) => list.length ? `<div class="examples-group"><h3>${title}</h3><div class="examples">${list.map(fig).join("")}</div></div>` : "";
    $("examples").innerHTML = group(`Highest probability — glaucoma suspected (${pos.length} of ${j.summary.n_suspected})`, pos) +
      group(`Lowest probability — not suspected (${neg.length} of ${ok.length - j.summary.n_suspected})`, neg);
    $("examples").querySelectorAll("figure[data-row]").forEach((f) => {
      const open = () => openDrawer(Number(f.dataset.row));
      f.addEventListener("click", open);
      f.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
    });
  }

  function renderChips() {
    const rows = state.job.rows;
    $("chips").innerHTML = FILTERS.map(([k, label, fn]) => `<button class="chip" type="button" data-filter="${k}" aria-pressed="${state.filter === k}">${label}<span class="c">${rows.filter(fn).length}</span></button>`).join("");
    $("chips").querySelectorAll("[data-filter]").forEach((b) => b.addEventListener("click", () => { state.filter = b.dataset.filter; renderChips(); renderRows(); }));
  }

  function renderRows() {
    const j = state.job, t = j.summary.threshold;
    const fn = (FILTERS.find((f) => f[0] === state.filter) || FILTERS[0])[2];
    const q = state.query.trim().toLowerCase();
    const { key, dir } = state.sort;
    const rows = j.rows.filter((r) => fn(r) && (!q || r.name.toLowerCase().includes(q))).sort((a, b) => {
      const va = a[key], vb = b[key];
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      return (va > vb ? 1 : va < vb ? -1 : 0) * dir;
    });
    document.querySelectorAll("th button[data-sort]").forEach((b) => { if (b.dataset.sort === key) b.dataset.dir = dir > 0 ? "asc" : "desc"; else delete b.dataset.dir; });
    const cols = j.labels_matched ? 6 : 5;
    $("rows").innerHTML = rows.map((r) => {
      if (r.error) return `<tr data-row="${r.index}" data-error="1"><td><div class="cell-img"><span class="ph" style="width:40px;height:40px;border-radius:6px;background:var(--surface-3);display:block"></span><span>${esc(r.name)}</span></div></td><td colspan="${cols - 1}" class="muted">Could not be analyzed: ${esc(r.error)}</td></tr>`;
      const pts = (r.prob - t) * 100;
      const segs = Array.from({ length: r.members_used }, (_, i) => `<i class="${r.members[i] >= t ? "on" : "off"}"></i>`).join("");
      const agree = r.suspected ? r.votes : r.members_used - r.votes;
      return `<tr data-row="${r.index}" tabindex="0">
        <td><div class="cell-img"><img src="${r.thumb}" alt="" loading="lazy"><span title="${esc(r.name)}">${esc(r.name)}</span></div></td>
        <td><span class="pbar"><span class="t"><i style="width:${(100 * r.prob).toFixed(1)}%;background:${r.suspected ? "var(--s2)" : "var(--s1)"}"></i><b style="left:${(100 * t).toFixed(1)}%"></b></span><span class="num">${fmt.pct(r.prob)}</span></span></td>
        <td><span class="tag ${r.suspected ? "pos" : "neg"}">${r.suspected ? icon.alert : icon.check}${r.suspected ? "Suspected" : "Not suspected"}</span></td>
        <td><span class="num">${r.suspected ? "Above" : "Below"} <span class="muted">(${pts >= 0 ? "+" : "−"}${Math.abs(pts).toFixed(1)} pts)</span></span>${isNear(r) ? ' <span class="muted">· near</span>' : ""}</td>
        <td><span class="mini-agree" aria-hidden="true">${segs}</span><span class="num">${agree} / ${r.members_used}</span></td>
        ${j.labels_matched ? `<td class="muted">${r.label === null || r.label === undefined ? "–" : r.label ? "Glaucoma" : "Normal"}</td>` : ""}
      </tr>`;
    }).join("") || `<tr class="empty-row"><td colspan="${cols}">No images match this filter.</td></tr>`;
  }
  document.addEventListener("click", (e) => {
    const tr = e.target.closest("#rows tr[data-row]");
    if (tr && !tr.dataset.error) openDrawer(Number(tr.dataset.row));
    const a = e.target.closest("[data-action]");
    if (a && a.dataset.action === "new") newAnalysis();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { const tr = e.target.closest && e.target.closest("#rows tr[data-row]"); if (tr && !tr.dataset.error) openDrawer(Number(tr.dataset.row)); }
    if (e.key === "Escape") closeDrawer();
  });

  function renderEvaluation(j) {
    const L = j.summary.labels, el = $("evaluation");
    if (!L) { el.innerHTML = ""; return; }
    const t = L.at_threshold || {};
    const both = L.auc !== undefined && L.auc !== null;
    el.innerHTML = `<div style="margin:28px 0 14px"><h2 style="font-size:20px">Evaluation against your labels</h2>
        <p class="small ink2" style="margin:6px 0 0">${L.n} labelled images (${L.positives} glaucoma, ${L.negatives} normal) matched by file name. ${esc(L.note || "")} The threshold is the fixed research threshold; it is never adjusted to these labels.</p></div>
      <div class="tiles">
        ${both ? `<div class="card tile"><div class="label">AUC</div><div class="value num">${fmt.p(L.auc)}</div><div class="sub">ranking, threshold-free</div></div>` : ""}
        <div class="card tile"><div class="label">Sensitivity</div><div class="value num">${fmt.pct(t.sensitivity)}</div><div class="sub">at the fixed threshold</div></div>
        <div class="card tile"><div class="label">Specificity</div><div class="value num">${fmt.pct(t.specificity)}</div><div class="sub">at the fixed threshold</div></div>
        ${both ? `<div class="card tile"><div class="label">Calibration (ECE)</div><div class="value num">${fmt.p(L.ece)}</div><div class="sub">${L.ece_raw !== undefined ? `raw ${fmt.p(L.ece_raw)} → scaled ${fmt.p(L.ece)} · ` : ""}Brier ${fmt.p(L.brier)} · ${L.ece_bins} bins</div></div>` : ""}
      </div>
      <div class="grid2">
        ${both ? `<div class="card"><div class="card-head"><h2>ROC curve</h2><span class="hint">AUC ${fmt.p(L.auc)}</span></div><div class="card-body"><div class="chart" id="c-roc"></div></div></div>` : ""}
        <div class="card"><div class="card-head"><h2>Confusion matrix</h2><span class="hint">fixed threshold ${fmt.pct(j.summary.threshold)}</span></div><div class="card-body"><div id="c-conf"></div></div></div>
        ${both ? `<div class="card"><div class="card-head"><h2>Reliability diagram</h2><span class="hint">${L.ece_bins} equal-count bins</span></div><div class="card-body">
            <div class="legend"><span><i style="background:transparent;border-top:2px dashed var(--s1);border-radius:0;height:0;width:16px"></i>Perfect calibration</span>${L.reliability_raw ? '<span><i style="background:var(--s2)"></i>Raw (circles)</span>' : ""}<span><i style="background:var(--s3);border-radius:2px"></i>Temperature-scaled (squares)</span></div>
            <div class="chart" id="c-rel"></div>
            <details class="data"><summary>Bin values</summary><table><thead><tr><th class="num">Images</th><th class="num">Mean predicted</th><th class="num">Observed</th></tr></thead><tbody>${(L.reliability || []).map((b) => `<tr><td class="num">${b.n}</td><td class="num">${fmt.p(b.mean_prob)}</td><td class="num">${fmt.p(b.frac_pos)}</td></tr>`).join("")}</tbody></table></details></div></div>
          <div class="card"><div class="card-head"><h2>Referral curve</h2><span class="hint">AURC ${fmt.p(L.risk_coverage.aurc)}</span></div><div class="card-body"><div class="chart" id="c-rc"></div>
            <p class="small ink2" style="margin:10px 0 0">If the least confident images were referred to a person, this is the error rate among the images the model kept.</p></div></div>` : ""}
      </div>`;
  }

  // ------------------------------------------------------------ drawer (batch row detail)
  let drawerIdx = null;
  async function openDrawer(i, explain = false) {
    const j = state.job;
    drawerIdx = i;
    const r = j.rows[i];
    $("drawer-title").textContent = r.name;
    $("scrim").classList.remove("hidden"); $("drawer").classList.remove("hidden");
    document.body.style.overflow = "hidden";
    $("drawer-body").innerHTML = `<div class="notice">${'<span class="spinner"></span>'}<span>Loading analysis…</span></div>`;
    try {
      const d = await api(`/api/jobs/${j.id}/items/${i}?explain=false`);
      if (drawerIdx !== i) return;
      paintDrawer(r, j, d, explain ? "running" : (d.cam ? "done" : "skipped"));
      if (explain) {
        const d2 = await api(`/api/jobs/${j.id}/items/${i}?explain=true`);
        if (drawerIdx === i) paintDrawer(r, j, d2, d2.cam ? "done" : "failed");
      }
    } catch (e) {
      $("drawer-body").innerHTML = `<div class="notice error">${icon.alert}<span>${esc(e.message)}</span></div>`;
    }
  }
  function paintDrawer(r, j, d, explainState) {
    $("drawer-body").innerHTML = resultHTML(r, j, d, { explainState, allowGenerate: explainState === "skipped" || explainState === "failed", labelled: r.label });
    drawScales($("drawer-body"), r);
    const g = $("drawer-body").querySelector("[data-action=explain]");
    if (g) g.addEventListener("click", () => openDrawer(drawerIdx, true));
  }
  function closeDrawer() {
    drawerIdx = null;
    $("scrim").classList.add("hidden"); $("drawer").classList.add("hidden");
    document.body.style.overflow = "";
  }
  $("drawer-close").addEventListener("click", closeDrawer);
  $("scrim").addEventListener("click", closeDrawer);

  // ------------------------------------------------------------ redraw charts on resize / theme
  let rt;
  const redraw = () => {
    if (!state.job || state.job.state !== "done") return;
    if (state.job.mode === "batch") { drawBatchCharts(); }
    else drawScales($("view-single"), state.job.rows[0]);
    if (drawerIdx !== null) drawScales($("drawer-body"), state.job.rows[drawerIdx]);
  };
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(redraw, 150); });
  window.addEventListener("themechange", redraw);

  // ------------------------------------------------------------ deep link: /?analysis=<id>
  const deep = new URLSearchParams(location.search).get("analysis");
  if (deep && /^[0-9a-f]{12}$/.test(deep)) { state.jobId = deep; show("progress"); poll(deep); }
})();
