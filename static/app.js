let analysisData = null;
let timelineChartInstance = null;
let classChartInstance = null;

const videoEl = document.getElementById("cctvVideo");
const canvasEl = document.getElementById("overlayCanvas");
const ctx = canvasEl.getContext("2d");

function switchTab(tabName) {
  document.querySelectorAll(".view-section").forEach((el) => el.classList.add("hidden"));
  document.getElementById(`view-${tabName}`).classList.remove("hidden");

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.remove("bg-cyan-600", "text-white", "font-medium");
    btn.classList.add("text-slate-300");
  });
  const activeBtn = document.getElementById(`nav-${tabName}`);
  activeBtn.classList.add("bg-cyan-600", "text-white", "font-medium");
  activeBtn.classList.remove("text-slate-300");
}

async function uploadAndAnalyze() {
  const input = document.getElementById("videoInput");
  const file = input.files[0];
  if (!file) {
    alert("Please select a CCTV video file first.");
    return;
  }

  // Load local preview immediately
  videoEl.src = URL.createObjectURL(file);

  const statusBanner = document.getElementById("statusBanner");
  const analyzeBtn = document.getElementById("analyzeBtn");
  statusBanner.classList.remove("hidden");
  statusBanner.textContent = "Computing SHA-256 hash & running YOLOv8 + OpenCV motion analysis on server...";
  analyzeBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.detail || "Analysis failed.");
    }

    analysisData = await response.json();
    statusBanner.textContent = `Analysis complete: ${analysisData.metadata.frames_analyzed} frames inspected across ${analysisData.metadata.duration_sec}s.`;
    renderAllResults();
  } catch (err) {
    statusBanner.textContent = `Error: ${err.message}`;
  } finally {
    analyzeBtn.disabled = false;
  }
}

function renderAllResults() {
  if (!analysisData) return;

  const { metadata, kpis, events, timeline, class_counts } = analysisData;

  // Hash & Metadata bar
  document.getElementById("hashBar").classList.remove("hidden");
  document.getElementById("metaHash").textContent = metadata.sha256;
  document.getElementById("metaStream").textContent = `${metadata.filename} | ${metadata.resolution} @ ${metadata.fps} FPS | ${metadata.size_mb} MB`;

  // KPIs
  document.getElementById("kpiFrames").textContent = kpis.frames_analyzed;
  document.getElementById("kpiMotion").textContent = `${kpis.peak_motion}%`;
  document.getElementById("kpiPersons").textContent = kpis.peak_persons;
  document.getElementById("kpiVehicles").textContent = kpis.peak_vehicles;
  document.getElementById("kpiAlerts").textContent = kpis.zone_alerts;

  // Live Feed List
  const liveFeed = document.getElementById("liveFeedList");
  liveFeed.innerHTML = events.length
    ? events
        .map(
          (ev) => `
      <div onclick="seekToTime(${ev.timestamp})" class="p-2.5 rounded bg-slate-950 border border-slate-800 hover:border-cyan-500 cursor-pointer">
        <div class="flex justify-between font-mono text-[11px]">
          <span class="text-cyan-400">[${ev.timestamp}s]</span>
          <span class="${ev.type === "ZONE INTRUSION" ? "text-rose-400" : "text-amber-400"} font-bold">${ev.type}</span>
        </div>
        <div class="text-slate-300 mt-1">${ev.detail}</div>
      </div>`
        )
        .join("")
    : `<p class="text-slate-400">No threshold alerts triggered in this clip.</p>`;

  // Event Table
  const tbody = document.getElementById("eventTableBody");
  tbody.innerHTML = events
    .map(
      (ev) => `
    <tr class="hover:bg-slate-800/40">
      <td class="py-2 px-3 font-mono text-cyan-400">${ev.timestamp}s</td>
      <td class="py-2 px-3 font-semibold ${ev.type === "ZONE INTRUSION" ? "text-rose-400" : "text-amber-400"}">${ev.type}</td>
      <td class="py-2 px-3 text-slate-300">${ev.detail}</td>
      <td class="py-2 px-3 font-mono">${ev.motion}%</td>
      <td class="py-2 px-3">
        <button onclick="seekToTime(${ev.timestamp})" class="text-cyan-400 underline">Jump to Frame</button>
      </td>
    </tr>`
    )
    .join("");

  // Automated Forensic Conclusion
  document.getElementById("autoConclusion").innerHTML = `
    <strong>Evidence File:</strong> ${metadata.filename} (${metadata.resolution}, ${metadata.duration_sec}s)<br/>
    <strong>Cryptographic Integrity (SHA-256):</strong> <code>${metadata.sha256}</code><br/>
    <strong>Analytical Findings:</strong> Across ${kpis.frames_analyzed} sampled forensic frames, the YOLOv8 + OpenCV pipeline observed a peak frame-differencing motion intensity of <strong>${kpis.peak_motion}%</strong>, with up to <strong>${kpis.peak_persons} person(s)</strong> and <strong>${kpis.peak_vehicles} vehicle(s)</strong> detected simultaneously. A total of <strong>${kpis.zone_alerts} restricted-zone intrusion event(s)</strong> were logged for investigator review.
  `;

  renderCharts(timeline, class_counts);
}

function renderCharts(timeline, classCounts) {
  if (timelineChartInstance) timelineChartInstance.destroy();
  if (classChartInstance) classChartInstance.destroy();

  const labels = timeline.map((t) => `${t.timestamp}s`);
  timelineChartInstance = new Chart(document.getElementById("timelineChart"), {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Motion Intensity (%)", data: timeline.map((t) => t.motion), borderColor: "#fbbf24", tension: 0.3 },
        { label: "Persons", data: timeline.map((t) => t.persons), borderColor: "#34d399", tension: 0.3 },
        { label: "Vehicles", data: timeline.map((t) => t.vehicles), borderColor: "#22d3ee", tension: 0.3 },
      ],
    },
    options: { responsive: true, plugins: { legend: { labels: { color: "#cbd5e1" } } } },
  });

  const classLabels = Object.keys(classCounts);
  classChartInstance = new Chart(document.getElementById("classChart"), {
    type: "doughnut",
    data: {
      labels: classLabels.length ? classLabels : ["No Detections"],
      datasets: [
        {
          data: classLabels.length ? Object.values(classCounts) : [1],
          backgroundColor: ["#22d3ee", "#34d399", "#fbbf24", "#f43f5e", "#a78bfa", "#fb923c"],
        },
      ],
    },
    options: { responsive: true, plugins: { legend: { labels: { color: "#cbd5e1" } } } },
  });
}

function seekToTime(seconds) {
  switchTab("studio");
  videoEl.currentTime = seconds;
  videoEl.play();
}

// Synchronized Canvas Overlay during Video Playback
videoEl.addEventListener("timeupdate", () => {
  if (!analysisData || !analysisData.timeline.length) return;

  canvasEl.width = videoEl.clientWidth;
  canvasEl.height = videoEl.clientHeight;
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

  // Draw Restricted Intrusion Zone
  const z = analysisData.zone;
  ctx.strokeStyle = "rgba(244, 63, 94, 0.85)";
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 4]);
  ctx.strokeRect(
    z.x1 * canvasEl.width,
    z.y1 * canvasEl.height,
    (z.x2 - z.x1) * canvasEl.width,
    (z.y2 - z.y1) * canvasEl.height
  );
  ctx.setLineDash([]);

  // Find nearest analyzed frame
  const now = videoEl.currentTime;
  const frameData = analysisData.timeline.reduce((prev, curr) =>
    Math.abs(curr.timestamp - now) < Math.abs(prev.timestamp - now) ? curr : prev
  );

  document.getElementById("liveTelemetry").textContent =
    `Time: ${now.toFixed(1)}s | Motion: ${frameData.motion}% | Detections: ${frameData.detections.length}`;

  frameData.detections.forEach((det) => {
    const [x1, y1, x2, y2] = det.bbox;
    const rx = x1 * canvasEl.width;
    const ry = y1 * canvasEl.height;
    const rw = (x2 - x1) * canvasEl.width;
    const rh = (y2 - y1) * canvasEl.height;

    const color =
      det.category === "person" ? "#34d399" : det.category === "vehicle" ? "#22d3ee" : "#fbbf24";

    ctx.strokeStyle = det.in_zone ? "#f43f5e" : color;
    ctx.lineWidth = 2;
    ctx.strokeRect(rx, ry, rw, rh);

    ctx.fillStyle = det.in_zone ? "#f43f5e" : color;
    ctx.font = "bold 11px monospace";
    ctx.fillText(`${det.label} ${Math.round(det.confidence * 100)}%`, rx, Math.max(12, ry - 4));
  });
});

function exportJSON() {
  if (!analysisData) return alert("Run an analysis first.");
  const blob = new Blob([JSON.stringify(analysisData, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "sentinel_ai_forensic_report.json";
  a.click();
}

function exportCSV() {
  if (!analysisData) return alert("Run an analysis first.");
  const rows = [["Timestamp(s)", "Type", "Category", "Detail", "Motion(%)"]];
  analysisData.events.forEach((e) => rows.push([e.timestamp, e.type, e.category, `"${e.detail}"`, e.motion]));
  const csv = rows.map((r) => r.join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "sentinel_ai_events.csv";
  a.click();
}
