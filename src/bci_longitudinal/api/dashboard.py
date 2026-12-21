# ruff: noqa: E501
"""Self-contained Interactive Clinical Longitudinal Dashboard (HTML5 + Canvas + FastAPI)."""

from __future__ import annotations

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>BCI Longitudinal Clinical Dashboard</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --good: #22c55e;
      --warn: #f59e0b;
      --bad: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    header {
      padding: 1rem 1.75rem;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: #0b1120;
    }
    header h1 { margin: 0; font-size: 1.2rem; letter-spacing: 0.01em; }
    header .badge {
      background: rgba(56, 189, 248, 0.15);
      color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 999px;
      padding: 0.2rem 0.75rem;
      font-size: 0.8rem;
    }
    main { max-width: 1280px; margin: 0 auto; padding: 1.25rem 1.75rem 3rem; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 0.9rem;
      margin-bottom: 1.25rem;
    }
    .kpi {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.9rem 1rem;
    }
    .kpi .label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; }
    .kpi .value { font-size: 1.55rem; font-weight: 700; margin-top: 0.2rem; color: #fff; }
    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 1rem;
      margin-bottom: 1rem;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem 1.2rem;
    }
    .card h2 {
      margin: 0 0 0.75rem;
      font-size: 1rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .controls { display: flex; flex-wrap: wrap; gap: 0.6rem; margin-bottom: 0.9rem; align-items: center; }
    select, input, button {
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.42rem 0.65rem;
      font-size: 0.88rem;
    }
    button {
      background: var(--accent);
      color: #0f172a;
      border: none;
      font-weight: 600;
      cursor: pointer;
    }
    button:hover { opacity: 0.9; }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { padding: 0.45rem 0.55rem; border-bottom: 1px solid var(--border); text-align: left; }
    th { color: var(--muted); font-weight: 600; }
    canvas {
      width: 100%;
      background: #0b1120;
      border: 1px solid var(--border);
      border-radius: 8px;
      display: block;
    }
    .pill {
      display: inline-block;
      padding: 0.12rem 0.5rem;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
    }
    .pill-pass { background: rgba(34,197,94,0.18); color: var(--good); }
    .pill-fail { background: rgba(239,68,68,0.18); color: var(--bad); }
    .muted { color: var(--muted); font-size: 0.85rem; }
  </style>
</head>
<body>
  <header>
    <h1>BCI Longitudinal Neurorehabilitation — Clinical Lakehouse</h1>
    <span class="badge" id="schema-badge">Loading...</span>
  </header>
  <main>
    <section class="kpi-grid">
      <div class="kpi"><div class="label">Subjects</div><div class="value" id="kpi-subjects">-</div></div>
      <div class="kpi"><div class="label">Sessions</div><div class="value" id="kpi-sessions">-</div></div>
      <div class="kpi"><div class="label">Streams (Zarr v3)</div><div class="value" id="kpi-streams">-</div></div>
      <div class="kpi"><div class="label">Recording Hours</div><div class="value" id="kpi-hours">-</div></div>
      <div class="kpi"><div class="label">Biomarkers</div><div class="value" id="kpi-biomarkers">-</div></div>
      <div class="kpi"><div class="label">Cohorts</div><div class="value" id="kpi-cohorts" style="font-size:0.95rem">-</div></div>
    </section>

    <section class="card" style="margin-bottom:1rem">
      <h2>Patient Longitudinal Explorer</h2>
      <div class="controls">
        <label for="subject-select" class="muted">Subject:</label>
        <select id="subject-select"></select>
        <label for="stream-select" class="muted">Stream:</label>
        <select id="stream-select"></select>
        <label for="start-sec" class="muted">Window Start (s):</label>
        <input id="start-sec" type="number" value="0" min="0" step="1" style="width:80px" />
        <button id="load-window-btn">Load 2s EEG Window &amp; QC</button>
      </div>
      <div id="subject-meta" class="muted"></div>
    </section>

    <section class="grid-2">
      <div class="card">
        <h2>Clinical Scale Trajectory (WISCI-II / LEMS / Fugl-Meyer / NIHSS / mRS)</h2>
        <canvas id="trajectory-canvas" height="220"></canvas>
        <div style="overflow-x:auto; margin-top:0.75rem">
          <table id="trajectory-table">
            <thead>
              <tr><th>Date</th><th>Timepoint</th><th>WISCI-II</th><th>LEMS</th><th>FM-UE</th><th>NIHSS</th><th>MBI</th><th>mRS</th></tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>EEG Signal Window Viewer (Zarr v3 Partial Slice) <span id="qc-status-pill"></span></h2>
        <canvas id="eeg-canvas" height="260"></canvas>
        <div id="qc-details" class="muted" style="margin-top:0.65rem"></div>
      </div>
    </section>

    <section class="card">
      <h2>Neurophysiological Biomarkers &amp; Clinical Correlations (Bandpower, ERD, BSI, CMC)</h2>
      <div style="overflow-x:auto">
        <table id="corr-table">
          <thead>
            <tr><th>Biomarker</th><th>Clinical Scale</th><th>N</th><th>Spearman &rho;</th><th>p-value</th><th>Pearson r</th></tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </section>
  </main>

  <script>
    let allSubjects = [];
    let allStreams = [];

    async function fetchJSON(url) {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
      return await r.json();
    }

    function fmt(v) { return (v === null || v === undefined) ? "—" : v; }

    function drawTrajectory(rows) {
      const canvas = document.getElementById("trajectory-canvas");
      const ctx = canvas.getContext("2d");
      const W = canvas.width = canvas.clientWidth || 500;
      const H = canvas.height = 220;
      ctx.clearRect(0, 0, W, H);
      if (!rows.length) {
        ctx.fillStyle = "#94a3b8";
        ctx.fillText("No clinical assessments recorded.", 20, H / 2);
        return;
      }

      const seriesDefs = [
        { key: "wisci_ii", label: "WISCI-II", color: "#38bdf8", max: 20 },
        { key: "asia_motor_lems", label: "LEMS", color: "#22c55e", max: 50 },
        { key: "fugl_meyer_ue", label: "FM-UE", color: "#f59e0b", max: 66 },
        { key: "nihss", label: "NIHSS", color: "#f43f5e", max: 42 },
        { key: "barthel_mbi", label: "MBI", color: "#a855f7", max: 100 },
        { key: "mrs", label: "mRS", color: "#fb923c", max: 6 }
      ];
      const active = seriesDefs.filter(s => rows.some(r => r[s.key] !== null && r[s.key] !== undefined));
      const padL = 42, padR = 20, padT = 28, padB = 28;

      ctx.strokeStyle = "#334155";
      ctx.beginPath();
      ctx.moveTo(padL, padT); ctx.lineTo(padL, H - padB); ctx.lineTo(W - padR, H - padB);
      ctx.stroke();

      let legX = padL;
      active.forEach(s => {
        ctx.strokeStyle = s.color;
        ctx.fillStyle = s.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        rows.forEach((r, i) => {
          const val = r[s.key];
          if (val === null || val === undefined) return;
          const x = padL + (rows.length === 1 ? (W - padL - padR) / 2 : (i / (rows.length - 1)) * (W - padL - padR));
          const y = (H - padB) - (val / s.max) * (H - padT - padB);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        rows.forEach((r, i) => {
          const val = r[s.key];
          if (val === null || val === undefined) return;
          const x = padL + (rows.length === 1 ? (W - padL - padR) / 2 : (i / (rows.length - 1)) * (W - padL - padR));
          const y = (H - padB) - (val / s.max) * (H - padT - padB);
          ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill();
        });
        ctx.font = "11px system-ui";
        ctx.fillText(`${s.label} (/${s.max})`, legX, 16);
        legX += 95;
      });
    }

    function drawEEG(samples, chNames) {
      const canvas = document.getElementById("eeg-canvas");
      const ctx = canvas.getContext("2d");
      const W = canvas.width = canvas.clientWidth || 500;
      const H = canvas.height = 260;
      ctx.clearRect(0, 0, W, H);
      const maxCh = Math.min(samples.length, 8);
      if (maxCh === 0) return;

      const rowH = H / maxCh;
      const padL = 52;
      ctx.font = "11px monospace";
      for (let c = 0; c < maxCh; c++) {
        const ch = samples[c];
        const mean = ch.reduce((a, b) => a + b, 0) / ch.length;
        let maxAbs = 1e-3;
        for (let i = 0; i < ch.length; i++) maxAbs = Math.max(maxAbs, Math.abs(ch[i] - mean));
        const midY = rowH * (c + 0.5);
        ctx.fillStyle = "#94a3b8";
        ctx.fillText((chNames[c] || `CH${c+1}`).slice(0, 6), 6, midY + 4);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        for (let i = 0; i < ch.length; i++) {
          const x = padL + (i / (ch.length - 1)) * (W - padL - 8);
          const y = midY - ((ch[i] - mean) / maxAbs) * (rowH * 0.4);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    }

    async function loadSubject(subjectId) {
      const sub = allSubjects.find(s => s.subject_id === subjectId);
      document.getElementById("subject-meta").textContent = sub
        ? `Cohort: ${sub.cohort} | Site: ${sub.site_id} | Etiology: ${sub.etiology} | Lesion: ${sub.lesion_level_or_territory || "n/a"} | Enrolled: ${sub.enrollment_date}`
        : "";

      const traj = await fetchJSON(`/subjects/${encodeURIComponent(subjectId)}/trajectory`).catch(() => []);
      drawTrajectory(traj);
      const tbody = document.querySelector("#trajectory-table tbody");
      tbody.innerHTML = traj.map(r => `<tr>
        <td>${fmt(r.assessment_date)}</td><td>${fmt(r.timepoint_label)}</td>
        <td>${fmt(r.wisci_ii)}</td><td>${fmt(r.asia_motor_lems)}</td>
        <td>${fmt(r.fugl_meyer_ue)}</td><td>${fmt(r.nihss)}</td>
        <td>${fmt(r.barthel_mbi)}</td><td>${fmt(r.mrs)}</td>
      </tr>`).join("");

      const subStreams = allStreams.filter(s => s.subject_id === subjectId);
      const sel = document.getElementById("stream-select");
      sel.innerHTML = subStreams.map(s => `<option value="${s.stream_id}">${s.stream_id} (${s.modality} ${s.sampling_rate_hz}Hz)</option>`).join("");
      if (subStreams.length) await loadWindowAndQC();
    }

    async function loadWindowAndQC() {
      const streamId = document.getElementById("stream-select").value;
      const startSec = Number(document.getElementById("start-sec").value || 0);
      if (!streamId) return;
      const [win, qc] = await Promise.all([
        fetchJSON(`/streams/${encodeURIComponent(streamId)}/window?start_sec=${startSec}&duration_sec=2.0&include_samples=true`),
        fetchJSON(`/streams/${encodeURIComponent(streamId)}/qc`)
      ]);
      drawEEG(win.samples || [], win.channel_names || []);
      const pill = document.getElementById("qc-status-pill");
      pill.innerHTML = qc.qc_passed
        ? `<span class="pill pill-pass">QC PASS (${(qc.qc_score * 100).toFixed(0)}%)</span>`
        : `<span class="pill pill-fail">QC FAIL (${(qc.qc_score * 100).toFixed(0)}%)</span>`;
      document.getElementById("qc-details").textContent =
        `Stream: ${streamId} | ${win.shape[0]} ch @ ${win.sampling_rate_hz} Hz | Bad channels (${qc.bad_channels.length}): ${qc.bad_channels.length ? qc.bad_channels.join(", ") : "None"}`;
    }

    async function init() {
      const [summary, subjects, streams, bio] = await Promise.all([
        fetchJSON("/summary"),
        fetchJSON("/subjects"),
        fetchJSON("/streams"),
        fetchJSON("/biomarkers?include_correlations=true")
      ]);
      allSubjects = subjects;
      allStreams = streams;
      document.getElementById("schema-badge").textContent = `Schema v${summary.schema_version}`;
      document.getElementById("kpi-subjects").textContent = summary.counts.subjects;
      document.getElementById("kpi-sessions").textContent = summary.counts.sessions;
      document.getElementById("kpi-streams").textContent = summary.counts.recording_streams;
      document.getElementById("kpi-hours").textContent = (summary.total_recording_sec / 3600).toFixed(2);
      document.getElementById("kpi-biomarkers").textContent = summary.counts.biomarker_features || 0;
      document.getElementById("kpi-cohorts").textContent = (summary.cohorts || []).join(", ") || "—";

      const corrBody = document.querySelector("#corr-table tbody");
      const corrs = bio.clinical_correlations || [];
      corrBody.innerHTML = corrs.length
        ? corrs.slice(0, 12).map(c => `<tr>
            <td>${c.biomarker}</td><td>${c.clinical_scale}</td><td>${c.n}</td>
            <td>${c.spearman_rho}</td><td>${c.spearman_p}</td><td>${c.pearson_r}</td>
          </tr>`).join("")
        : `<tr><td colspan="6" class="muted">Run <code>bci-lake biomarkers</code> to populate neurophysiological correlations.</td></tr>`;

      const subSel = document.getElementById("subject-select");
      subSel.innerHTML = subjects.map(s => `<option value="${s.subject_id}">${s.subject_id} (${s.cohort})</option>`).join("");
      subSel.addEventListener("change", () => loadSubject(subSel.value));
      document.getElementById("load-window-btn").addEventListener("click", loadWindowAndQC);
      if (subjects.length) await loadSubject(subjects[0].subject_id);
    }
    init().catch(err => {
      document.getElementById("schema-badge").textContent = "Error: " + err.message;
    });
  </script>
</body>
</html>
"""
