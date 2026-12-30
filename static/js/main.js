/* ==========================================================================
   PetroAI Studio — Frontend Controller, Multi-Well Configurator & Canvas UI
   ========================================================================== */
(function () {
  "use strict";

  const PRT_COLORS = { 1: "#9CA3AF", 2: "#8B4513", 3: "#2CA02C", 4: "#DC2626" };
  const PRT_NAMES  = {
    1: "PRT 1 (Poor / Non-Res)",
    2: "PRT 2 (Moderate)",
    3: "PRT 3 (Good Sandstone)",
    4: "PRT 4 (Excellent Flow Unit)",
  };
  const OVERRIDE_ROLES = ["GR", "RHOB", "NPHI", "RT", "DTCO", "DTSM", "VSH", "PHIT", "PHIE", "SW"];

  const state = {
    pendingFiles: [],
    sessionId: null,
    datasetLabel: "",
    detectedWells: [],     // full metadata from backend
    wellConfigs: {},       // well_id -> { selected, role, zone_top, zone_bot, curve_overrides }
    activeJobId: null,
    pollTimer: null,
    result: null,
    activeTab: "overview",
    wellFilter: "ALL",
    lightboxList: [],
    lightboxIdx: 0,
  };

  const $ = (id) => document.getElementById(id);

  // ---------- Theme Controller ----------
  function initTheme() {
    const saved = localStorage.getItem("petroai_theme") || "system";
    applyTheme(saved);
    document.querySelectorAll(".theme-btn").forEach((btn) => {
      btn.addEventListener("click", () => applyTheme(btn.dataset.themeVal));
    });
  }

  function applyTheme(mode) {
    document.documentElement.setAttribute("data-theme", mode);
    localStorage.setItem("petroai_theme", mode);
    document.querySelectorAll(".theme-btn").forEach((b) => {
      b.setAttribute("aria-checked", b.dataset.themeVal === mode ? "true" : "false");
    });
  }

  // ---------- Alert & View Switcher ----------
  function showAlert(msg) {
    $("alert-text").textContent = msg;
    $("alert-banner").classList.remove("hidden");
  }

  function hideAlert() {
    $("alert-banner").classList.add("hidden");
  }

  function setStepView(stepNum) {
    hideAlert();
    const views = ["view-upload", "view-configure", "view-progress", "view-results"];
    views.forEach((vid, idx) => {
      $(vid).classList.toggle("hidden", idx + 1 !== stepNum);
    });
    for (let i = 1; i <= 4; i++) {
      const pill = $(`step-ind-${i}`);
      pill.classList.remove("active", "done");
      if (i < stepNum) pill.classList.add("done");
      else if (i === stepNum) pill.classList.add("active");
    }
    $("btn-reset-app").classList.toggle("hidden", stepNum === 1);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ---------- File Drag-and-Drop & Direct Paste ----------
  function initUploadHandlers() {
    const dz = $("dropzone");
    const fi = $("file-input");

    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fi.click();
      }
    });
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer && e.dataTransfer.files) {
        addPendingFiles(Array.from(e.dataTransfer.files));
      }
    });
    fi.addEventListener("change", () => {
      if (fi.files) addPendingFiles(Array.from(fi.files));
      fi.value = "";
    });

    $("btn-clear-files").addEventListener("click", () => {
      state.pendingFiles = [];
      renderPendingFiles();
    });

    $("btn-upload-files").addEventListener("click", uploadSelectedFiles);
    $("btn-load-volve").addEventListener("click", loadVolveBenchmark);
    $("btn-detect-pasted").addEventListener("click", uploadPastedCsv);
    $("btn-fill-sample-paste").addEventListener("click", fillSampleSnippet);
    $("alert-close").addEventListener("click", hideAlert);

    $("btn-reset-app").addEventListener("click", () => {
      if (state.pollTimer) clearInterval(state.pollTimer);
      state.pendingFiles = [];
      renderPendingFiles();
      setStepView(1);
    });
    $("btn-back-upload").addEventListener("click", () => setStepView(1));
    $("btn-reconfigure-wells").addEventListener("click", () => setStepView(2));
    $("btn-run-compute").addEventListener("click", startComputeJob);
  }

  function addPendingFiles(files) {
    const existingNames = new Set(state.pendingFiles.map((f) => f.name));
    files.forEach((f) => {
      if (!existingNames.has(f.name)) {
        state.pendingFiles.push(f);
        existingNames.add(f.name);
      }
    });
    renderPendingFiles();
  }

  function renderPendingFiles() {
    const wrap = $("selected-files-list");
    wrap.innerHTML = "";
    state.pendingFiles.forEach((f, idx) => {
      const kb = (f.size / 1024).toFixed(1);
      const row = document.createElement("div");
      row.className = "file-chip";
      row.innerHTML = `
        <div><strong>${escapeHtml(f.name)}</strong><span class="file-chip-meta">(${kb} KB)</span></div>
        <button type="button" class="file-remove-btn" aria-label="Remove file">&times;</button>
      `;
      row.querySelector("button").addEventListener("click", () => {
        state.pendingFiles.splice(idx, 1);
        renderPendingFiles();
      });
      wrap.appendChild(row);
    });
    $("btn-upload-files").disabled = state.pendingFiles.length === 0;
    $("btn-clear-files").classList.toggle("hidden", state.pendingFiles.length === 0);
  }

  async function uploadSelectedFiles() {
    if (!state.pendingFiles.length) return;
    const btn = $("btn-upload-files");
    const origTxt = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Uploading & Detecting Wells...";
    try {
      const fd = new FormData();
      state.pendingFiles.forEach((f) => fd.append("files", f, f.name));
      const resp = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Upload failed");
      onDatasetDetected(data);
    } catch (err) {
      showAlert(err.message);
    } finally {
      btn.disabled = state.pendingFiles.length === 0;
      btn.textContent = origTxt;
    }
  }

  function fillSampleSnippet() {
    const rows = [
      "WELL,DEPTH,GR,RHOB,NPHI,RT,RXO,DTCO,DTSM,PERM_CORE,PHI_CORE",
    ];
    const specs = [
      ["Well_North_A", 2950.0, 65, true],
      ["Well_South_B", 3080.0, 60, true],
    ];
    specs.forEach(([wname, d0, n, cored]) => {
      for (let i = 0; i < n; i++) {
        const d = (d0 + i * 0.5).toFixed(2);
        const igr = Math.max(0.03, Math.min(0.92, 0.45 + 0.36 * Math.sin(i * 0.22)));
        const vsh = Math.max(0.02, Math.min(0.92, 0.33 * (Math.pow(2.0, 2.0 * igr) - 1.0)));
        const gr = (18 + 115 * igr).toFixed(1);
        const phi = Math.max(0.04, 0.28 - 0.21 * vsh);
        const rhob = (2.65 - 1.65 * phi).toFixed(3);
        const nphi = (phi + 0.08 * vsh).toFixed(3);
        const rt = Math.pow(10, 0.3 + 2.1 * (1 - vsh)).toFixed(2);
        const rxo = (parseFloat(rt) * 0.65).toFixed(2);
        const dtSolid = (1 - vsh) * 55.5 + vsh * 95.0;
        const dtco = ((1 - phi) * dtSolid + phi * 189.0).toFixed(2);
        const vp = 304800.0 / parseFloat(dtco);
        const sand = 0.80416 * vp - 855.88;
        const shale = 0.76969 * vp - 867.35;
        const vsGc = 0.5 * ((1 - vsh) * sand + vsh * shale + 1 / ((1 - vsh) / sand + vsh / shale));
        const dtsm = (304800.0 / Math.min(vsGc, vp / Math.SQRT2)).toFixed(2);
        let pk = "", pp = "";
        if (cored && i % 3 === 0) {
          const phiz = phi / (1 - phi);
          const fziG = 4.65 * Math.pow(1 - vsh, 1.30);
          pk = ((fziG / 0.0314) ** 2 * phi * phiz * phiz).toFixed(3);
          pp = phi.toFixed(4);
        }
        rows.push(`${wname},${d},${gr},${rhob},${nphi},${rt},${rxo},${dtco},${dtsm},${pk},${pp}`);
      }
    });
    $("paste-csv-input").value = rows.join("\n");
  }

  async function uploadPastedCsv() {
    const raw = $("paste-csv-input").value.trim();
    if (!raw || raw.split("\n").length < 6) {
      showAlert("Please paste a valid CSV/TSV table with a header row and at least 5 depth rows.");
      return;
    }
    const btn = $("btn-detect-pasted");
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Parsing & Detecting Wells...";
    try {
      const blob = new Blob([raw], { type: "text/csv" });
      const fd = new FormData();
      fd.append("files", blob, "Pasted_Well_Dataset.csv");
      const resp = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Could not parse pasted data");
      onDatasetDetected(data);
    } catch (err) {
      showAlert(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = orig;
    }
  }

  async function loadVolveBenchmark() {
    const btn = $("btn-load-volve");
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Loading 4-Well Volve Benchmark...";
    try {
      const resp = await fetch("/api/load-demo", { method: "POST" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to load Volve dataset");
      onDatasetDetected(data);
    } catch (err) {
      showAlert(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = orig;
    }
  }

  // ---------- View 2: Automatic Well Detection & Interactive Well Count ----------
  function onDatasetDetected(payload) {
    state.sessionId = payload.session_id;
    state.datasetLabel = payload.dataset_label;
    state.detectedWells = payload.wells || [];
    state.wellConfigs = {};

    const N = state.detectedWells.length;
    state.detectedWells.forEach((w) => {
      state.wellConfigs[w.well_id] = {
        selected: true,
        role: w.recommended_role,
        zone_top: w.zone_top,
        zone_bot: w.zone_bot,
        curve_overrides: {},
      };
    });

    $("det-headline").textContent = `Automatically Detected ${N} Well${N !== 1 ? "s" : ""} in Your Dataset`;
    $("det-subline").textContent = `${payload.dataset_label} — Verify or customize how many wells you want to compute below.`;
    $("det-stat-wells").textContent = String(N);
    $("det-stat-samples").textContent = payload.total_samples.toLocaleString();
    $("det-stat-cored").textContent = String(payload.cored_well_count);
    $("det-stat-sonic").textContent = String(payload.sonic_well_count);

    // Build quick-select pills ("1 Well", "2 Wells", ..., "All N Wells")
    const pillsWrap = $("well-count-pills");
    pillsWrap.innerHTML = "";
    for (let k = 1; k <= N; k++) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "count-pill";
      b.dataset.k = String(k);
      b.textContent = k === N && N > 1 ? `All ${N} Wells` : `${k} Well${k > 1 ? "s" : ""}`;
      b.addEventListener("click", () => selectTopKWells(k));
      pillsWrap.appendChild(b);
    }

    const numInput = $("well-count-input");
    numInput.max = String(N);
    numInput.value = String(N);
    $("well-count-of-total").textContent = `of ${N} detected`;
    numInput.onchange = () => {
      let val = parseInt(numInput.value, 10);
      if (isNaN(val) || val < 1) val = 1;
      if (val > N) val = N;
      selectTopKWells(val);
    };

    rebalanceRolesForSelection();
    renderWellConfigCards();
    setStepView(2);
  }

  function selectTopKWells(k) {
    // Select top-K wells sorted by priority_rank
    const sorted = [...state.detectedWells].sort((a, b) => a.priority_rank - b.priority_rank);
    sorted.forEach((w, idx) => {
      state.wellConfigs[w.well_id].selected = idx < k;
    });
    rebalanceRolesForSelection();
    renderWellConfigCards();
  }

  function rebalanceRolesForSelection() {
    const selectedOrdered = state.detectedWells
      .filter((w) => state.wellConfigs[w.well_id].selected)
      .sort((a, b) => a.priority_rank - b.priority_rank);

    const K = selectedOrdered.length;
    if (K === 1) {
      state.wellConfigs[selectedOrdered[0].well_id].role = "single_split";
    } else if (K >= 2) {
      // Ensure at least 1 train and 1 blind_test; assign smart defaults if coming from single_split or missing
      selectedOrdered.forEach((w, idx) => {
        const cur = state.wellConfigs[w.well_id].role;
        if (cur === "single_split") {
          state.wellConfigs[w.well_id].role = idx === 0 ? "train" : (idx === 1 ? "blind_test" : "propagation");
        }
      });
      const rolesNow = selectedOrdered.map((w) => state.wellConfigs[w.well_id].role);
      if (!rolesNow.includes("train")) {
        state.wellConfigs[selectedOrdered[0].well_id].role = "train";
      }
      const afterTrain = selectedOrdered.filter((w) => state.wellConfigs[w.well_id].role !== "train");
      if (!afterTrain.length) state.wellConfigs[selectedOrdered[K - 1].well_id].role = "blind_test";
      if (afterTrain.length > 0 && !afterTrain.some((w) => state.wellConfigs[w.well_id].role === "blind_test")) {
        state.wellConfigs[afterTrain[0].well_id].role = "blind_test";
      }
    }
  }

  function syncCountControlsUI() {
    const N = state.detectedWells.length;
    const sel = state.detectedWells.filter((w) => state.wellConfigs[w.well_id].selected);
    const K = sel.length;

    $("well-count-input").value = String(K);
    document.querySelectorAll(".count-pill").forEach((b) => {
      b.classList.toggle("active", parseInt(b.dataset.k, 10) === K);
    });

    $("well-question-helper").textContent =
      `Currently computing ${K} of ${N} detected well${N !== 1 ? "s" : ""}. ` +
      (K === 1
        ? "Single-well mode automatically performs a chronological 78% Train / 22% Blind-Test depth split."
        : "Multi-well mode trains on your Training well(s), selects models on the Validation / Selection well, and evaluates additional wells.");

    const trainNames = sel.filter((w) => state.wellConfigs[w.well_id].role === "train").map((w) => w.well_name);
    const blindNames = sel.filter((w) => state.wellConfigs[w.well_id].role === "blind_test").map((w) => w.well_name);
    const propNames  = sel.filter((w) => state.wellConfigs[w.well_id].role === "propagation").map((w) => w.well_name);

    $("launch-summary-title").textContent = `Computing ${K} of ${N} Detected Well${N !== 1 ? "s" : ""}`;
    if (K === 0) {
      $("launch-summary-roles").textContent = "Select at least 1 well above to run the pipeline.";
    } else if (K === 1) {
      $("launch-summary-roles").textContent = `Single-Well 78% Train / 22% Validation Split on ${sel[0].well_name} (raw split before preprocessing)`;
    } else {
      $("launch-summary-roles").textContent =
        `Train: ${trainNames.join(", ") || "Auto"}  |  Validation / Selection: ${blindNames.join(", ") || "Auto"}` +
        (propNames.length ? `  |  Additional / Propagation: ${propNames.join(", ")}` : "");
    }
    $("btn-run-compute").disabled = K === 0;
  }

  function renderWellConfigCards() {
    const grid = $("wells-cards-grid");
    grid.innerHTML = "";
    const selCount = state.detectedWells.filter((w) => state.wellConfigs[w.well_id].selected).length;

    state.detectedWells.forEach((w) => {
      const cfg = state.wellConfigs[w.well_id];
      const card = document.createElement("div");
      card.className = `well-card ${cfg.selected ? "selected" : "unselected"}`;

      const roleLabelMap = {
        train: "Training Well",
        blind_test: "Validation / Selection",
        propagation: "Additional / Propagation",
        single_split: "78%/22% Split",
      };

      const curveBadges = w.detected_curves
        .map((c) => `<span class="curve-tag ${c === "DTCO" || c === "DTSM" ? "sonic" : ""}">${escapeHtml(c)}</span>`)
        .join("");
      const coreSrcLabel = w.core_source ? ` &middot; ${escapeHtml(w.core_source)}` : "";
      const coreBadge = w.n_core_plugs > 0
        ? `<span class="curve-tag core">&#10003; ${w.n_core_plugs} Core Plugs${coreSrcLabel}</span>`
        : `<span class="curve-tag">Uncored</span>`;

      const overrideSelects = OVERRIDE_ROLES.map((r) => {
        const mapped = cfg.curve_overrides[r] ?? w.curve_map[r] ?? "";
        const fallback = ["VSH", "PHIT", "SW", "DTCO", "DTSM"].includes(r) ? "Compute" : "Use fallback";
        const opts = [`<option value="">${fallback}</option>`]
          .concat(
            w.all_columns.map(
              (col) => `<option value="${escapeHtml(col)}" ${col === mapped ? "selected" : ""}>${escapeHtml(col)}</option>`
            )
          )
          .join("");
        return `
          <div class="form-field">
            <label>${r}</label>
            <select data-override-role="${r}">${opts}</select>
          </div>
        `;
      }).join("");

      card.innerHTML = `
        <div class="well-card-hdr">
          <label class="well-check-wrap">
            <input type="checkbox" class="well-select-cb" ${cfg.selected ? "checked" : ""} />
            <div>
              <span class="well-name-txt">${escapeHtml(w.well_name)}</span>
              <span class="well-src-txt">${escapeHtml(w.source_file)} &bull; ${w.n_samples.toLocaleString()} rows (${w.depth_min}–${w.depth_max} ${w.depth_unit})</span>
            </div>
          </label>
          <span class="role-badge role-${cfg.role}">${roleLabelMap[cfg.role] || cfg.role}</span>
        </div>

        <div class="curve-tags">${coreBadge}${curveBadges}</div>

        <div class="well-form-grid">
          <div class="form-field full">
            <label>Well Computing Role</label>
            <select class="well-role-select" ${!cfg.selected || selCount === 1 ? "disabled" : ""}>
              ${
                selCount === 1 && cfg.selected
                  ? `<option value="single_split" selected>Single-Well 78% Train / 22% Validation Split</option>`
                  : `
                    <option value="train" ${cfg.role === "train" ? "selected" : ""}>Train (Model Calibration &amp; FZI Thresholds)</option>
                    <option value="blind_test" ${cfg.role === "blind_test" ? "selected" : ""}>Validation / Model Selection (8-Model Benchmark &amp; GBT SHAP)</option>
                    <option value="propagation" ${cfg.role === "propagation" ? "selected" : ""}>Additional / Field Propagation Well</option>
                  `
              }
            </select>
          </div>
          <div class="form-field">
            <label>Zone Top (${w.depth_unit})</label>
            <input type="number" step="0.5" class="well-ztop" value="${cfg.zone_top}" ${!cfg.selected ? "disabled" : ""} />
          </div>
          <div class="form-field">
            <label>Zone Bottom (${w.depth_unit})</label>
            <input type="number" step="0.5" class="well-zbot" value="${cfg.zone_bot}" ${!cfg.selected ? "disabled" : ""} />
          </div>
        </div>

        <details class="override-details">
          <summary>Curve Mnemonic Mapping (${Object.keys(w.curve_map).length} auto-mapped)</summary>
          <div class="override-grid">${overrideSelects}</div>
        </details>
      `;

      // Wire events
      card.querySelector(".well-select-cb").addEventListener("change", (e) => {
        cfg.selected = e.target.checked;
        rebalanceRolesForSelection();
        renderWellConfigCards();
      });

      card.querySelector(".well-role-select").addEventListener("change", (e) => {
        cfg.role = e.target.value;
        renderWellConfigCards();
      });

      card.querySelector(".well-ztop").addEventListener("change", (e) => {
        cfg.zone_top = Number.isFinite(e.target.valueAsNumber) ? e.target.valueAsNumber : w.zone_top;
      });
      card.querySelector(".well-zbot").addEventListener("change", (e) => {
        cfg.zone_bot = Number.isFinite(e.target.valueAsNumber) ? e.target.valueAsNumber : w.zone_bot;
      });

      card.querySelectorAll("[data-override-role]").forEach((sel) => {
        sel.addEventListener("change", (e) => {
          const r = e.target.dataset.overrideRole;
          cfg.curve_overrides[r] = e.target.value;
        });
      });

      grid.appendChild(card);
    });

    syncCountControlsUI();
  }

  // ---------- View 3: Launch Computation & Poll Progress ----------
  async function startComputeJob() {
    const selectedPayload = state.detectedWells
      .filter((w) => state.wellConfigs[w.well_id].selected)
      .map((w) => {
        const c = state.wellConfigs[w.well_id];
        return {
          well_id: w.well_id,
          role: c.role,
          zone_top: c.zone_top,
          zone_bot: c.zone_bot,
          curve_overrides: c.curve_overrides,
        };
      });

    if (!selectedPayload.length) {
      showAlert("Please select at least 1 well to compute.");
      return;
    }

    const petrophys_params = {
      rho_ma: $("param-rhoma").valueAsNumber,
      rho_f: $("param-rhof").valueAsNumber,
      a: $("param-a").valueAsNumber,
      m: $("param-m").valueAsNumber,
      n: $("param-n").valueAsNumber,
      rw: $("param-rw").valueAsNumber,
      rsh: $("param-rsh").valueAsNumber,
      vsh_method: $("param-vsh-method").value,
      sw_method: $("param-sw-method").value,
    };
    const { rho_ma, rho_f, a, m, n, rw, rsh } = petrophys_params;
    if (![rho_ma, rho_f, a, m, n, rw].every((v) => Number.isFinite(v) && v > 0)
        || rho_ma <= rho_f || !Number.isFinite(rsh) || rsh < 0) {
      showAlert("Use positive densities with matrix > fluid, positive a, m, n and Rw, and Rsh ≥ 0.");
      return;
    }
    const dpi = parseInt($("param-dpi").value, 10) || 280;

    setStepView(3);
    updateProgressUI(3, "Submitting selected wells to PetroAI computation engine...", []);

    try {
      const resp = await fetch("/api/compute", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.sessionId,
          selected_wells: selectedPayload,
          petrophys_params,
          dpi,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to start computation job");

      state.activeJobId = data.job_id;
      if (state.pollTimer) clearInterval(state.pollTimer);
      state.pollTimer = setInterval(pollJobStatus, 550);
    } catch (err) {
      setStepView(2);
      showAlert(err.message);
    }
  }

  async function pollJobStatus() {
    if (!state.activeJobId) return;
    try {
      const resp = await fetch(`/api/jobs/${state.activeJobId}`);
      const job = await resp.json();
      if (!resp.ok) throw new Error(job.error || "Error polling job status");

      updateProgressUI(job.progress || 0, job.message || "", job.logs || []);

      if (job.status === "completed" && job.result) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        state.result = job.result;
        state.activeTab = "overview";
        state.wellFilter = "ALL";
        renderResultsStudio();
        setStepView(4);
      } else if (job.status === "failed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        setStepView(2);
        showAlert(job.message || "Computation failed.");
      }
    } catch (err) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      setStepView(2);
      showAlert(err.message);
    }
  }

  function updateProgressUI(pct, msg, logs) {
    $("prog-pct-badge").textContent = `${pct}%`;
    $("prog-bar-fill").style.width = `${Math.max(3, pct)}%`;
    $("prog-bar-wrap").setAttribute("aria-valuenow", String(pct));
    $("prog-stage-msg").textContent = msg;
    const term = $("prog-terminal");
    term.innerHTML = logs.map((l) => `<div>${escapeHtml(l)}</div>`).join("");
    term.scrollTop = term.scrollHeight;
  }

  // ---------- View 4: Results Dashboard, Tables, Gallery & Interactive Canvas ----------
  function renderResultsStudio() {
    const res = state.result;
    if (!res) return;

    const totalDetected = state.detectedWells.length;
    $("res-run-headline").textContent =
      `Computed ${res.computed_well_count} of ${totalDetected} Detected Well${totalDetected !== 1 ? "s" : ""} in ${res.elapsed_sec}s`;
    $("res-run-sub").textContent =
      `${res.figures.length} Publication Figures Generated  •  Amaefule FZI Cutoffs: [${res.fzi_cutoffs.join(", ")}] µm`;

    // Wire Export URLs
    $("exp-zip-btn").href = res.exports.zip_url;
    $("exp-pptx-btn").href = res.exports.pptx_url;
    $("exp-docx-btn").href = res.exports.docx_url;

    const csvSel = $("exp-csv-select");
    csvSel.innerHTML = `<option value="">Download CSV Logs &amp; Tables (${res.exports.csv_urls.length})...</option>`;
    res.exports.csv_urls.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.url;
      opt.textContent = c.name;
      csvSel.appendChild(opt);
    });
    csvSel.onchange = () => {
      if (csvSel.value) {
        window.location.href = csvSel.value;
        csvSel.selectedIndex = 0;
      }
    };

    // Render 5 Executive KPI Cards
    const ws = res.winners.sonic;
    const wp = res.winners.permeability;
    const wr = res.winners.rock_types;
    const diag = res.prt_diagnostics || {};
    const plugKpiMeta = diag.plug_acc_pct != null
      ? ` &bull; Core Plugs = <strong>${diag.plug_acc_pct.toFixed(1)}%</strong>`
      : "";
    $("kpi-strip").innerHTML = `
      <div class="kpi-card navy">
        <div class="kpi-label">Wells Computed</div>
        <div class="kpi-value">${res.computed_well_count} of ${totalDetected} Wells</div>
        <div class="kpi-meta">${res.computed_wells.map((w) => escapeHtml(w.well_name)).join(", ")}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Selected Sonic Model</div>
        <div class="kpi-value">${escapeHtml(ws.model)}</div>
        <div class="kpi-meta">DTCO R² = <strong>${ws.DTCO_R2.toFixed(4)}</strong> &bull; DTSM R² = <strong>${ws.DTSM_R2.toFixed(4)}</strong></div>
      </div>
      <div class="kpi-card teal">
        <div class="kpi-label">Selected Permeability (log₁₀ K)</div>
        <div class="kpi-value">${escapeHtml(wp.model)}</div>
        <div class="kpi-meta">R² = <strong>${wp.R2.toFixed(4)}</strong> &bull; Med. Factor = <strong>${(wp.Median_Factor || 1).toFixed(2)}&times;</strong></div>
      </div>
      <div class="kpi-card violet">
        <div class="kpi-label">Selected Rock Type (PRT_REF)</div>
        <div class="kpi-value">${escapeHtml(wr.model)}</div>
        <div class="kpi-meta">PRT_REF = <strong>${wr.Accuracy.toFixed(1)}%</strong>${plugKpiMeta}</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label">PIML Post-Prediction Check</div>
        <div class="kpi-value">${res.piml_violations.toFixed(2)}% with ν &lt; 0</div>
        <div class="kpi-meta">Enforced DTSM &ge; &radic;2&middot;DTCO (&nu; &ge; 0)</div>
      </div>
    `;

    // Wire tab buttons
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === state.activeTab);
      btn.setAttribute("aria-selected", btn.dataset.tab === state.activeTab ? "true" : "false");
      btn.onclick = () => {
        state.activeTab = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.tab === state.activeTab);
          b.setAttribute("aria-selected", b.dataset.tab === state.activeTab ? "true" : "false");
        });
        renderActiveTab();
      };
    });

    renderActiveTab();
  }

  function paradigmBadge(p) {
    const cls = p.includes("PIML") ? "p-piml" : (p.includes("Window") ? "p-dl" : "p-ml");
    return `<span class="paradigm-pill ${cls}">${escapeHtml(p)}</span>`;
  }

  function buildFigureGalleryHTML(figs, singleCol = false) {
    state.lightboxList = figs;
    if (!figs.length) {
      return `<div class="card"><p style="margin:0;color:var(--text-secondary);">No figures in this category.</p></div>`;
    }
    return `
      <div class="fig-grid ${singleCol ? "single-col" : ""}">
        ${figs
          .map(
            (f, idx) => `
          <article class="fig-card">
            <div class="fig-card-hdr">
              <h3 class="fig-card-title">${escapeHtml(f.title)}</h3>
              <div style="display:flex;gap:0.4rem;">
                <button type="button" class="btn btn-outline" style="padding:0.28rem 0.6rem;font-size:0.76rem;" data-zoom-idx="${idx}">Zoom</button>
                <a href="${f.url}" download="${escapeHtml(f.filename)}" class="btn btn-outline" style="padding:0.28rem 0.6rem;font-size:0.76rem;">PNG</a>
              </div>
            </div>
            <div class="fig-img-wrap" data-zoom-idx="${idx}">
              <img src="${f.url}" alt="${escapeHtml(f.title)}" loading="lazy" />
            </div>
            <div class="fig-card-cap">${escapeHtml(f.caption)}</div>
          </article>
        `
          )
          .join("")}
      </div>
    `;
  }

  function attachGalleryLightboxEvents(container) {
    container.querySelectorAll("[data-zoom-idx]").forEach((el) => {
      el.addEventListener("click", () => {
        openLightbox(parseInt(el.dataset.zoomIdx, 10));
      });
    });
  }

  function renderActiveTab() {
    const res = state.result;
    const area = $("tab-content-area");
    const tab = state.activeTab;

    if (tab === "overview") {
      const figs = res.figures.filter((f) => f.category === "overview");
      const wellsRows = res.computed_wells
        .map(
          (w) => `
        <tr>
          <td><strong>${escapeHtml(w.well_name)}</strong></td>
          <td><span class="role-badge role-${w.role}">${escapeHtml(w.role.replace("_", " "))}</span></td>
          <td>${w.zone_top} – ${w.zone_bot} ${escapeHtml(w.depth_unit)}</td>
          <td>${w.n_samples.toLocaleString()}</td>
          <td>${w.n_core_plugs > 0 ? `${w.n_core_plugs} plugs` : "Uncored"}</td>
          <td>DTCO ${w.has_dtco ? "log" : "synthetic"} · DTSM ${w.has_dtsm ? "log" : "synthetic"}</td>
          <td>${w.phie_is_proxy ? "PHIT proxy" : "PHIE log"}</td>
          <td>${w.rsh === null ? "Archie" : `Simandoux · Rsh ${w.rsh.toPrecision(4)} Ω·m`}</td>
        </tr>`
        )
        .join("");

      area.innerHTML = `
        ${buildFigureGalleryHTML(figs, true)}
        <div class="card" style="margin-top:1.25rem;">
          <h3 style="margin:0 0 0.75rem;">Computed Wells &amp; Reservoir Interval Summary</h3>
          <div class="table-wrap" style="margin-bottom:0;">
            <table class="bench-table">
              <thead>
                <tr>
                  <th>Well Name</th><th>Assigned Role</th><th>Active Reservoir Interval</th>
                  <th>Depth Samples</th><th>Core Data</th><th>Sonic Availability</th><th>Flow porosity</th><th>SW gap model</th>
                </tr>
              </thead>
              <tbody>${wellsRows}</tbody>
            </table>
          </div>
        </div>
      `;
      attachGalleryLightboxEvents(area);
      return;
    }

    if (tab === "techlog_qc") {
      const allQcFigs = res.figures.filter((f) => f.category === "techlog_qc");
      const filtered =
        state.wellFilter === "ALL" ? allQcFigs : allQcFigs.filter((f) => f.well_id === state.wellFilter);

      const filterBtns = [
        `<button type="button" class="count-pill ${state.wellFilter === "ALL" ? "active" : ""}" data-wf="ALL">All Computed Wells (${res.computed_wells.length})</button>`,
      ]
        .concat(
          res.computed_wells.map(
            (w) =>
              `<button type="button" class="count-pill ${state.wellFilter === w.well_id ? "active" : ""}" data-wf="${w.well_id}">${escapeHtml(w.well_name)}</button>`
          )
        )
        .join("");

      area.innerHTML = `
        <div class="filter-pills">${filterBtns}</div>
        ${buildFigureGalleryHTML(filtered, false)}
      `;
      area.querySelectorAll("[data-wf]").forEach((b) => {
        b.addEventListener("click", () => {
          state.wellFilter = b.dataset.wf;
          renderActiveTab();
        });
      });
      attachGalleryLightboxEvents(area);
      return;
    }

    if (tab === "eda") {
      const figs = res.figures.filter((f) => f.category === "eda");
      area.innerHTML = buildFigureGalleryHTML(figs, false);
      attachGalleryLightboxEvents(area);
      return;
    }

    if (tab === "sonic") {
      const sonic = res.winners.sonic;
      const source = (count) => count ? `${count} measured samples` : "generated reference only";
      const figs = res.figures.filter((f) => f.category === "sonic");
      const winModel = res.winners.sonic.model;
      const rows = res.benchmarks.sonic
        .map(
          (r) => `
        <tr class="${r.model === winModel ? "winner-row" : ""}">
          <td>${paradigmBadge(r.paradigm)}</td>
          <td>${escapeHtml(r.model)} ${r.model === winModel ? "&#9733;" : ""}</td>
          <td>${r.DTCO_R2.toFixed(4)}</td>
          <td>${r.DTCO_RMSE.toFixed(2)}</td>
          <td>${r.DTCO_MAE.toFixed(2)}</td>
          <td>${r.DTSM_R2.toFixed(4)}</td>
          <td>${r.DTSM_RMSE.toFixed(2)}</td>
          <td>${r.DTSM_MAE.toFixed(2)}</td>
          <td>${r.viol_Vs_gt_Vp_pct.toFixed(2)}%</td>
          <td><strong>${r.viol_nu_lt_0_pct.toFixed(2)}%</strong></td>
        </tr>`
        )
        .join("");

      area.innerHTML = `
        <p>DTCO uses ${source(sonic.DTCO_measured_count)}. DTSM uses ${source(sonic.DTSM_measured_count)}.</p>
        <div class="table-wrap">
          <table class="bench-table">
            <thead>
              <tr>
                <th>Paradigm</th><th>Architecture (8 Models)</th>
                <th>DTCO R² (—)</th><th>DTCO RMSE (µs/ft)</th><th>DTCO MAE (µs/ft)</th>
                <th>DTSM R² (—)</th><th>DTSM RMSE (µs/ft)</th><th>DTSM MAE (µs/ft)</th>
                <th>Viol. V<sub>s</sub>&gt;V<sub>p</sub> (%)</th><th>Viol. &nu;&lt;0 (%)</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
        ${buildFigureGalleryHTML(figs, false)}
      `;
      attachGalleryLightboxEvents(area);
      return;
    }

    if (tab === "permeability") {
      const figs = res.figures.filter((f) => f.category === "permeability");
      const winModel = res.winners.permeability.model;
      const evalNote = res.perm_evaluated_on_core
        ? `Evaluated strictly on ${res.n_blind_core_plugs} depth-matched laboratory core plugs on log₁₀(K). Because the validation well selects the top model, evaluate final generalization on an independent cored well.`
        : `Evaluated against modelled reference log₁₀(K) across the validation interval.`;

      const rows = res.benchmarks.permeability
        .map(
          (r) => `
        <tr class="${r.model === winModel ? "winner-row" : ""}">
          <td>${paradigmBadge(r.paradigm)}</td>
          <td>${escapeHtml(r.model)} ${r.model === winModel ? "&#9733;" : ""}</td>
          <td>${r.R2.toFixed(4)}</td>
          <td>${r.RMSE.toFixed(3)}</td>
          <td>${r.MAE.toFixed(3)}</td>
          <td><strong>${(r.Median_Factor || 1).toFixed(2)}&times;</strong></td>
        </tr>`
        )
        .join("");

      area.innerHTML = `
        <p style="margin:0 0 0.65rem;font-size:0.86rem;color:var(--text-secondary);font-weight:600;">${escapeHtml(evalNote)}</p>
        <div class="table-wrap">
          <table class="bench-table">
            <thead>
              <tr>
                <th>Model Family</th><th>Model Implementation</th>
                <th>log₁₀(K) R² (—)</th><th>RMSE (log₁₀ mD)</th><th>MAE (log₁₀ mD)</th><th>Median Error Factor (&times;)</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
        ${buildFigureGalleryHTML(figs, false)}
      `;
      attachGalleryLightboxEvents(area);
      return;
    }

    if (tab === "rock_types") {
      const figs = res.figures.filter((f) => f.category === "rock_types");
      const winModel = res.winners.rock_types.model;
      const diag = res.prt_diagnostics || {};
      const rows = res.benchmarks.rock_types
        .map(
          (r) => `
        <tr class="${r.model === winModel ? "winner-row" : ""}">
          <td>${paradigmBadge(r.paradigm)}</td>
          <td>${escapeHtml(r.model)} ${r.model === winModel ? "&#9733;" : ""}</td>
          <td>${r.Accuracy.toFixed(1)}%</td>
          <td>${r.Weighted_F1.toFixed(1)}%</td>
          <td>${r.Macro_Precision.toFixed(1)}%</td>
          <td>${r.Macro_Recall.toFixed(1)}%</td>
          <td>${r.Macro_F1.toFixed(1)}%</td>
          <td>${r.Kappa.toFixed(3)}</td>
          <td>${r.Core_Plug_Acc != null ? `${r.Core_Plug_Acc.toFixed(1)}%` : "N/A"}</td>
        </tr>`
        )
        .join("");

      let diagCard = "";
      if (diag.n_total) {
        const dRows = [
          [`Selected classifier vs. all generated reference classes (PRT_REF)`, `${diag.ref_matches} / ${diag.n_total}`, `${diag.ref_acc_pct.toFixed(1)}%`],
          [`Deterministic shale-only VSH formula vs. PRT_REF (${diag.outside_core_share_pct.toFixed(1)}% uncored interval)`, `${diag.shale_matches} / ${diag.n_total}`, `${diag.shale_acc_pct.toFixed(1)}%`],
        ];
        if (diag.n_outside_core > 0) {
          dRows.push([`Selected classifier vs. PRT_REF outside core range`, `${diag.outside_core_matches} / ${diag.n_outside_core}`, `${diag.outside_core_acc_pct.toFixed(1)}%`]);
        }
        if (diag.n_inside_core > 0) {
          dRows.push([`Selected classifier vs. blended PRT_REF inside core range`, `${diag.inside_core_matches} / ${diag.n_inside_core}`, `${diag.inside_core_acc_pct.toFixed(1)}%`]);
        }
        if (diag.n_plugs > 0) {
          dRows.push([`Selected classifier vs. classes calculated directly from discrete core-plug k &amp; &phi;`, `${diag.plug_matches} / ${diag.n_plugs}`, `${diag.plug_acc_pct.toFixed(1)}%`]);
        }
        diagCard = `
          <div class="card" style="margin-bottom:1.2rem;">
            <h3 style="margin:0 0 0.45rem;font-size:0.98rem;">Reference vs. Core-Plug Rock-Type Breakdown (${escapeHtml(diag.validation_well || "")})</h3>
            <p style="margin:0 0 0.75rem;font-size:0.83rem;color:var(--text-secondary);">
              <code>PRT_REF</code> is derived from <code>FZI_REF</code> using training-well FZI cutoffs (ignoring any uploaded facies curve). Outside the cored interval, <code>FZI_REF</code> depends on <code>VSH</code>, which is also a classifier input; compare the proxy and discrete core-plug results separately.
            </p>
            <div class="table-wrap" style="margin-bottom:0;">
              <table class="bench-table">
                <thead><tr><th>Comparison</th><th>Matches</th><th>Agreement</th></tr></thead>
                <tbody>${dRows.map(([lbl, m, a]) => `<tr><td>${lbl}</td><td>${escapeHtml(m)}</td><td><strong>${escapeHtml(a)}</strong></td></tr>`).join("")}</tbody>
              </table>
            </div>
          </div>`;
      }

      area.innerHTML = `
        ${diagCard}
        <div class="table-wrap">
          <table class="bench-table">
            <thead>
              <tr>
                <th>Model Family</th><th>Model Implementation</th>
                <th>PRT_REF Accuracy (%)</th><th>Weighted F1 (%)</th>
                <th>Macro Precision (%)</th><th>Macro Recall (%)</th>
                <th>Macro F1 (%)</th><th>Cohen's &kappa;</th><th>Core-Plug FZI Acc (%)</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
        ${buildFigureGalleryHTML(figs, false)}
      `;
      attachGalleryLightboxEvents(area);
      return;
    }

    if (tab === "shap") {
      const figs = res.figures.filter((f) => f.category === "shap");
      if (!res.shap) {
        area.innerHTML = `<div class="card"><p style="margin:0;">SHAP attribution requires NumPy Gradient Boosted Trees.</p></div>`;
        return;
      }
      const feats = res.shap.features;
      const shapRows = feats
        .map(
          (f, i) => `
        <tr>
          <td><strong>${escapeHtml(f)}</strong></td>
          <td>${res.shap.DTCO_mean_abs[i].toFixed(3)}</td>
          <td>${res.shap.DTSM_mean_abs[i].toFixed(3)}</td>
          <td>${res.shap.PERM_mean_abs[i].toFixed(3)}</td>
          <td>${res.shap.PRT_mean_abs[i].toFixed(3)}</td>
        </tr>`
        )
        .join("");

      area.innerHTML = `
        <p style="margin:0 0 0.65rem;font-size:0.85rem;color:var(--text-secondary);font-weight:600;">
          Interventional Monte-Carlo Shapley attributions computed on the <strong>NumPy Gradient Boosted Trees</strong> models across the 7 non-elastic inputs (even where a depth-window MLP achieved the top validation score).
        </p>
        <div class="table-wrap">
          <table class="bench-table">
            <thead>
              <tr>
                <th>NumPy Boosted Trees Input</th>
                <th>DTCO Mean |SHAP| (µs/ft)</th>
                <th>DTSM Mean |SHAP| (µs/ft)</th>
                <th>log₁₀(K) Mean |SHAP| (log₁₀ mD)</th>
                <th>PRT_REF 1–4 Cumulative |SHAP| (Log-Odds)</th>
              </tr>
            </thead>
            <tbody>${shapRows}</tbody>
          </table>
        </div>
        ${buildFigureGalleryHTML(figs, false)}
      `;
      attachGalleryLightboxEvents(area);
      return;
    }

    if (tab === "propagation") {
      const figs = res.figures.filter((f) => f.category === "propagation");
      const mwRows = (res.benchmarks.multiwell_sonic || [])
        .map(
          (r) => `
        <tr>
          <td><strong>${escapeHtml(r.well_name)}</strong></td>
          <td>${escapeHtml(r.role)}</td>
          <td>${r.n_samples.toLocaleString()}</td>
          <td>${r.DTCO_R2.toFixed(4)}</td>
          <td>${r.DTCO_RMSE.toFixed(2)}</td>
          <td>${r.DTSM_R2.toFixed(4)}</td>
          <td>${r.DTSM_RMSE.toFixed(2)}</td>
        </tr>`
        )
        .join("");

      const mwTable = mwRows
        ? `
        <div class="table-wrap">
          <table class="bench-table">
            <thead>
              <tr>
                <th>Well Name</th><th>Validation Role</th><th>Samples</th>
                <th>DTCO R² (—)</th><th>DTCO RMSE (µs/ft)</th>
                <th>DTSM R² (—)</th><th>DTSM RMSE (µs/ft)</th>
              </tr>
            </thead>
            <tbody>${mwRows}</tbody>
          </table>
        </div>`
        : "";

      area.innerHTML = `${mwTable}${buildFigureGalleryHTML(figs, false)}`;
      attachGalleryLightboxEvents(area);
      return;
    }

    if (tab === "explorer") {
      renderInteractiveExplorerAndEquations(area, res);
    }
  }

  // ---------- Tab 9: HTML5 Canvas Log Viewer, Cross-Plotter & Governing Equations ----------
  function renderInteractiveExplorerAndEquations(area, res) {
    const wellKeys = Object.keys(res.interactive_wells);
    const wellOpts = wellKeys
      .map((wid) => {
        const w = res.interactive_wells[wid];
        return `<option value="${wid}">${escapeHtml(w.well_name)} (${escapeHtml(w.role)})</option>`;
      })
      .join("");

    const curveChoices = ["PHIT", "PHIE", "RHOB", "NPHI", "GR", "VSH", "SW", "DTCO_PRED", "DTSM_PRED", "PERM_PRED", "FZI_PRED"];
    const xOpts = curveChoices
      .map((c) => `<option value="${c}" ${c === "PHIT" ? "selected" : ""}>${c}</option>`)
      .join("");
    const yOpts = curveChoices
      .map((c) => `<option value="${c}" ${c === "PERM_PRED" ? "selected" : ""}>${c}</option>`)
      .join("");

    area.innerHTML = `
      <div class="explorer-grid">
        <div class="card">
          <div class="canvas-toolbar">
            <strong style="font-size:0.98rem;">Interactive Multi-Track Log Explorer</strong>
            <select id="exp-well-sel" aria-label="Select well for interactive log viewer" style="padding:0.38rem 0.6rem;border-radius:6px;border:1px solid var(--border-strong);background:var(--bg-surface-alt);color:var(--text-primary);font-weight:600;">
              ${wellOpts}
            </select>
          </div>
          <div class="canvas-box">
            <canvas id="log-canvas" width="760" height="470"></canvas>
          </div>
          <div id="log-hover-readout" class="hover-readout">
            Move the cursor over tracks to inspect reference and predicted values at displayed depths.
          </div>
        </div>

        <div class="card">
          <div class="canvas-toolbar">
            <strong style="font-size:0.98rem;">Interactive PRT Cross-Plotter</strong>
            <label style="font-size:0.78rem;font-weight:700;">X:
              <select id="xp-x-sel" style="padding:0.32rem;border-radius:6px;border:1px solid var(--border-strong);background:var(--bg-surface-alt);color:var(--text-primary);">${xOpts}</select>
            </label>
            <label style="font-size:0.78rem;font-weight:700;">Y:
              <select id="xp-y-sel" style="padding:0.32rem;border-radius:6px;border:1px solid var(--border-strong);background:var(--bg-surface-alt);color:var(--text-primary);">${yOpts}</select>
            </label>
          </div>
          <div class="canvas-box">
            <canvas id="xp-canvas" width="520" height="470"></canvas>
          </div>
          <div class="hover-readout" style="display:flex;gap:0.8rem;flex-wrap:wrap;">
            <span><strong style="color:#9CA3AF;">&#9679;</strong> PRT 1: Poor</span>
            <span><strong style="color:#8B4513;">&#9679;</strong> PRT 2: Moderate</span>
            <span><strong style="color:#2CA02C;">&#9679;</strong> PRT 3: Good</span>
            <span><strong style="color:#DC2626;">&#9679;</strong> PRT 4: Excellent</span>
          </div>
        </div>
      </div>

      <div class="card">
        <h3 style="margin:0 0 0.85rem;">Equations and modelling assumptions</h3>
        <div class="eq-grid">
          <div class="eq-card">
            <h4>1. Shale volume, porosity and water saturation</h4>
            <div class="eq-formula">I = (GR − GR<sub>5</sub>)/(GR<sub>95</sub> − GR<sub>5</sub>), bounded to [0, 1]<br>
              V<sub>sh</sub> = I (linear), 0.33(2<sup>2I</sup> − 1) (older) or 0.083(2<sup>3.7I</sup> − 1) (Tertiary)<br>
              φ<sub>D</sub> = (ρ<sub>ma</sub> − ρ<sub>b</sub>)/(ρ<sub>ma</sub> − ρ<sub>f</sub>)<br>
              Archie S<sub>w</sub> = [a R<sub>w</sub> / (φ<sub>e</sub><sup>m</sup> R<sub>t</sub>)]<sup>1/n</sup><br>
              Modified Simandoux 1/R<sub>t</sub> = φ<sub>e</sub><sup>m</sup>S<sub>w</sub><sup>n</sup>/[a R<sub>w</sub>(1 − V<sub>sh</sub>)] + V<sub>sh</sub>S<sub>w</sub>/R<sub>sh</sub></div>
            <p class="eq-desc">With both logs, the estimate uses the RMS of φ<sub>N</sub> and φ<sub>D</sub> for neutron crossover and their arithmetic mean otherwise. Simandoux assumes water-filled pure shale. The printed form has m = n = 2. Rider (2000), PDF p. 87. Schlumberger, PDF pp. 57 and 137, Eqs. 5-7b and 8-33. Dandekar, PDF p. 89.</p>
          </div>
          <div class="eq-card">
            <h4>2. Permeability and Amaefule FZI (µm)</h4>
            <div class="eq-formula">RQI = 0.0314√(k / φ<sub>e</sub>) &nbsp;|&nbsp; φ<sub>z</sub> = φ<sub>e</sub>/(1 − φ<sub>e</sub>)<br>
              FZI = RQI/φ<sub>z</sub> &nbsp;|&nbsp; k = (FZI/0.0314)² φ<sub>e</sub>³/(1 − φ<sub>e</sub>)²</div>
            <p class="eq-desc">Use k in mD and effective porosity as a fraction. PHIT substitutes for missing PHIE. FZI_REF uses reference permeability for rock typing. FZI_PRED uses the model’s predicted permeability. The classifier predicts PRT separately. Amaefule et al. (1993, SPE 26436) and Dandekar, PDF p. 71, Eq. 4.53.</p>
          </div>
          <div class="eq-card">
            <h4>3. Pearson Correlation Matrix (r<sub>jk</sub>) &amp; Elastic Quarantine</h4>
            <div class="eq-formula">r<sub>jk</sub> = &Sigma;(x<sub>ij</sub> &minus; x&#772;<sub>j</sub>)(x<sub>ik</sub> &minus; x&#772;<sub>k</sub>) / &radic;[&Sigma;(x<sub>ij</sub> &minus; x&#772;<sub>j</sub>)&sup2; &Sigma;(x<sub>ik</sub> &minus; x&#772;<sub>k</sub>)&sup2;]</div>
            <p class="eq-desc">Quantifies pairwise linear collinearity across the 7 non-elastic inputs and 4 subsurface targets while strictly quarantining derived elastic moduli.</p>
          </div>
          <div class="eq-card">
            <h4>4. NumPy Gradient Boosted Trees &amp; Random Forest</h4>
            <div class="eq-formula">L<sup>(t)</sup> = &Sigma; [g<sub>i</sub> f<sub>t</sub>(x<sub>i</sub>) + &frac12; h<sub>i</sub> f<sub>t</sub>&sup2;(x<sub>i</sub>)] + &frac12;&lambda;&Sigma;w<sub>j</sub>&sup2; &nbsp;|&nbsp; w<sub>j</sub>* = &minus;G<sub>j</sub>/(H<sub>j</sub>+&lambda;)</div>
            <p class="eq-desc">Custom NumPy 2nd-order L2-regularized gradient boosted trees and unshrunk bootstrap CART trees using quantile split candidates.</p>
          </div>
          <div class="eq-card">
            <h4>5. Fixed Depth-Window Features &amp; NumPy MLPs</h4>
            <div class="eq-formula">w<sub>attn</sub> = softmax(W q<sup>T</sup>/√d)</div>
            <p class="eq-desc">The five windowed neural models compute fixed rolling filters, forward/backward exponential depth averages, or scaled dot-product window summaries (L=15) feeding 2-layer Adam MLPs. Multi-Task MLP shares hidden weights across all four targets.</p>
          </div>
          <div class="eq-card">
            <h4>6. Physics-Constrained MLP (PIML — SI m/s &amp; Post-Prediction Bound)</h4>
            <div class="eq-formula">V<sub>p</sub> = 304,800/DTCO &nbsp;|&nbsp; ρ<sub>b</sub> = ${res.gardner_coefficient.toFixed(5)} V<sub>p</sub><sup>0.25</sup><br>
              Sand A = 0.80416 V<sub>p</sub> − 855.88 &nbsp;|&nbsp; Shale B = 0.76969 V<sub>p</sub> − 867.35<br>
              V<sub>s,GC</sub> = ½[(1 − v)A + vB + 1/((1 − v)/A + v/B)]<br>
              Post-prediction projection: DTSM ← max(DTSM, √2 DTCO)</div>
            <p class="eq-desc">Velocities use m/s and slownesses use µs/ft. Gardner’s coefficient is fitted on measured training sonic samples. Zero ν &lt; 0 violations verify enforcement of the post-prediction projection.</p>
            <p class="eq-desc"><em>Refs:</em> Zoback, <em>Reservoir Geomechanics</em> (2007, Ch. 3, printed pp. 61–69); Schlumberger (Ch. 5 Eqs. 5-1a &amp; 5-4, Ch. 13 Table 13-1); Gardner et al. (1974); Greenberg &amp; Castagna (1992).</p>
          </div>
        </div>
      </div>
    `;

    const wellSel = $("exp-well-sel");
    const xSel = $("xp-x-sel");
    const ySel = $("xp-y-sel");
    const logCanvas = $("log-canvas");
    const xpCanvas = $("xp-canvas");

    let hoverIdx = null;

    function redrawBoth() {
      const w = res.interactive_wells[wellSel.value];
      if (!w) return;
      drawLogCanvas(logCanvas, w, hoverIdx);
      drawCrossplotCanvas(xpCanvas, w, xSel.value, ySel.value);
    }

    wellSel.addEventListener("change", () => {
      hoverIdx = null;
      redrawBoth();
    });
    xSel.addEventListener("change", redrawBoth);
    ySel.addEventListener("change", redrawBoth);

    logCanvas.addEventListener("mousemove", (e) => {
      const w = res.interactive_wells[wellSel.value];
      if (!w) return;
      const rect = logCanvas.getBoundingClientRect();
      const yRel = ((e.clientY - rect.top) / rect.height) * logCanvas.height;
      const topPad = 42, botPad = 14;
      const plotH = logCanvas.height - topPad - botPad;
      const frac = Math.max(0, Math.min(1, (yRel - topPad) / plotH));
      hoverIdx = Math.round(frac * (w.depth.length - 1));
      drawLogCanvas(logCanvas, w, hoverIdx);
      const i = hoverIdx;
      $("log-hover-readout").textContent =
        `Depth: ${w.depth[i].toFixed(2)} ${w.depth_unit}  |  GR: ${w.GR[i].toFixed(1)}  |  PHIT: ${w.PHIT[i].toFixed(3)}  |  ` +
        `DTCO (Ref/Pred): ${w.DTCO[i].toFixed(1)} / ${w.DTCO_PRED[i].toFixed(1)} µs/ft  |  ` +
        `PERM_PRED: ${w.PERM_PRED[i].toFixed(2)} mD  |  PRT_PRED: ${PRT_NAMES[w.PRT_PRED[i]]}`;
    });

    logCanvas.addEventListener("mouseleave", () => {
      hoverIdx = null;
      redrawBoth();
    });

    redrawBoth();
  }

  function drawLogCanvas(canvas, w, hoverIdx) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#FFFDF0";
    ctx.fillRect(0, 0, W, H);

    const topY = 42, botY = H - 14, plotH = botY - topY;
    const leftX = 56;
    const tracks = [
      { title: "GR (0–150)", color: "#15803D", fn: (i) => w.GR[i] / 150 },
      { title: "PHIT (0.45–0)", color: "#1D4ED8", fn: (i) => 1 - w.PHIT[i] / 0.45 },
      { title: "DTCO Ref/Pred", color: "#0F172A", fn: (i) => (140 - w.DTCO[i]) / 90, fn2: (i) => (140 - w.DTCO_PRED[i]) / 90, color2: "#DC2626" },
      { title: "DTSM Ref/Pred", color: "#0F172A", fn: (i) => (240 - w.DTSM[i]) / 160, fn2: (i) => (240 - w.DTSM_PRED[i]) / 160, color2: "#2563EB" },
      { title: "log₁₀K (-2..4)", color: "#0D9488", fn: (i) => (Math.log10(Math.max(w.PERM_PRED[i], 0.01)) + 2) / 6 },
      { title: "PRT_PRED", isPrt: true },
    ];
    const tw = (W - leftX - 12) / tracks.length;
    const n = w.depth.length;

    // Depth ticks
    ctx.fillStyle = "#0F172A";
    ctx.font = "bold 10px sans-serif";
    ctx.textAlign = "right";
    for (let s = 0; s <= 5; s++) {
      const idx = Math.min(n - 1, Math.round((s / 5) * (n - 1)));
      const yy = topY + (s / 5) * plotH;
      ctx.fillText(`${w.depth[idx].toFixed(0)}${w.depth_unit}`, leftX - 6, yy + 4);
      ctx.strokeStyle = "#E2E8F0";
      ctx.beginPath();
      ctx.moveTo(leftX, yy);
      ctx.lineTo(W - 12, yy);
      ctx.stroke();
    }

    tracks.forEach((tr, ti) => {
      const x0 = leftX + ti * tw;
      ctx.fillStyle = "#FFFFFF";
      ctx.fillRect(x0 + 2, topY, tw - 4, plotH);
      ctx.strokeStyle = "#0F172A";
      ctx.lineWidth = 1.1;
      ctx.strokeRect(x0 + 2, topY, tw - 4, plotH);

      ctx.fillStyle = "#0F172A";
      ctx.font = "bold 10.5px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(tr.title, x0 + tw / 2, 24);

      if (tr.isPrt) {
        const rowH = plotH / Math.max(n - 1, 1);
        for (let i = 0; i < n; i++) {
          ctx.fillStyle = PRT_COLORS[w.PRT_PRED[i]] || "#9CA3AF";
          ctx.fillRect(x0 + 3, topY + (i / Math.max(n - 1, 1)) * plotH, tw - 6, rowH + 1);
        }
      } else {
        const plotLine = (fn, col, dashed) => {
          ctx.save();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.4;
          if (dashed) ctx.setLineDash([4, 3]);
          ctx.beginPath();
          for (let i = 0; i < n; i++) {
            const v = Math.max(0, Math.min(1, fn(i)));
            const xx = x0 + 4 + v * (tw - 8);
            const yy = topY + (i / Math.max(n - 1, 1)) * plotH;
            if (i === 0) ctx.moveTo(xx, yy);
            else ctx.lineTo(xx, yy);
          }
          ctx.stroke();
          ctx.restore();
        };
        plotLine(tr.fn, tr.color, false);
        if (tr.fn2) plotLine(tr.fn2, tr.color2, true);
      }
    });

    if (hoverIdx !== null && hoverIdx >= 0 && hoverIdx < n) {
      const hy = topY + (hoverIdx / Math.max(n - 1, 1)) * plotH;
      ctx.strokeStyle = "#DC2626";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(leftX, hy);
      ctx.lineTo(W - 12, hy);
      ctx.stroke();
    }
  }

  function drawCrossplotCanvas(canvas, w, xKey, yKey) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillRect(0, 0, W, H);

    const padL = 58, padR = 20, padT = 28, padB = 46;
    const pw = W - padL - padR, ph = H - padT - padB;

    const rawX = w[xKey] || w.PHIT;
    const rawY = w[yKey] || w.PERM_PRED;
    const isLogX = xKey === "PERM_PRED" || xKey === "FZI_PRED";
    const isLogY = yKey === "PERM_PRED" || yKey === "FZI_PRED";

    const xv = rawX.map((v) => (isLogX ? Math.log10(v) : v));
    const yv = rawY.map((v) => (isLogY ? Math.log10(v) : v));

    const xmin = Math.min(...xv), xmax = Math.max(...xv) + 1e-6;
    const ymin = Math.min(...yv), ymax = Math.max(...yv) + 1e-6;

    ctx.strokeStyle = "#CBD5E1";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const gx = padL + (g / 4) * pw;
      const gy = padT + (g / 4) * ph;
      ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + ph); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + pw, gy); ctx.stroke();

      ctx.fillStyle = "#475569";
      ctx.font = "bold 10px sans-serif";
      const xVal = xmin + (g / 4) * (xmax - xmin);
      const yVal = ymax - (g / 4) * (ymax - ymin);
      ctx.textAlign = "center";
      ctx.fillText(isLogX ? `10^${xVal.toFixed(1)}` : xVal.toFixed(2), gx, padT + ph + 16);
      ctx.textAlign = "right";
      ctx.fillText(isLogY ? `10^${yVal.toFixed(1)}` : yVal.toFixed(2), padL - 6, gy + 4);
    }

    ctx.strokeStyle = "#0F172A";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(padL, padT, pw, ph);

    for (let i = 0; i < xv.length; i++) {
      const px = padL + ((xv[i] - xmin) / (xmax - xmin)) * pw;
      const py = padT + (1 - (yv[i] - ymin) / (ymax - ymin)) * ph;
      ctx.fillStyle = PRT_COLORS[w.PRT_PRED[i]] || "#2563EB";
      ctx.globalAlpha = 0.78;
      ctx.beginPath();
      ctx.arc(px, py, 3.6, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1.0;

    ctx.fillStyle = "#0F172A";
    ctx.font = "bold 12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`${isLogX ? "log scale · " : ""}${xKey}`, padL + pw / 2, H - 10);
    ctx.save();
    ctx.translate(15, padT + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(`${isLogY ? "log scale · " : ""}${yKey}`, 0, 0);
    ctx.restore();
  }

  // ---------- Lightbox Controller ----------
  function initLightbox() {
    $("lb-close").addEventListener("click", closeLightbox);
    $("lb-prev").addEventListener("click", () => stepLightbox(-1));
    $("lb-next").addEventListener("click", () => stepLightbox(1));
    $("lightbox").addEventListener("click", (e) => {
      if (e.target.id === "lightbox") closeLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if ($("lightbox").classList.contains("hidden")) return;
      if (e.key === "Escape") closeLightbox();
      if (e.key === "ArrowLeft") stepLightbox(-1);
      if (e.key === "ArrowRight") stepLightbox(1);
    });
  }

  function openLightbox(idx) {
    if (!state.lightboxList.length) return;
    state.lightboxIdx = Math.max(0, Math.min(state.lightboxList.length - 1, idx));
    updateLightboxSlide();
    $("lightbox").classList.remove("hidden");
  }

  function closeLightbox() {
    $("lightbox").classList.add("hidden");
  }

  function stepLightbox(delta) {
    if (!state.lightboxList.length) return;
    state.lightboxIdx = (state.lightboxIdx + delta + state.lightboxList.length) % state.lightboxList.length;
    updateLightboxSlide();
  }

  function updateLightboxSlide() {
    const item = state.lightboxList[state.lightboxIdx];
    if (!item) return;
    $("lb-title").textContent = item.title;
    $("lb-caption").textContent = item.caption;
    $("lb-img").src = item.url;
    $("lb-download").href = item.url;
    $("lb-download").setAttribute("download", item.filename);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---------- Boot ----------
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initUploadHandlers();
    initLightbox();
  });
})();
