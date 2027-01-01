(() => {
  const MAX_SIZE_BYTES = 100 * 1024 * 1024;
  const ALLOWED_EXTENSIONS = [".mp4", ".avi", ".mov"];
  const HISTORY_PAGE_SIZE = 5;

  const state = {
    currentJobId: null,
    currentStatus: null,
    pollTimer: null,
    isStarting: false,
    uploadController: null,
    analyticsData: null,
    recoveryData: null,
    snapshotImage: null,
    linePoints: [],
    savedLineResult: null,
    zoneEvents: [],
    historyItems: [],
    historyPage: 1,
    charts: {
      dashOverview: null,
      vehicleDist: null,
      classBar: null,
      direction: null,
      timeline: null,
    },
  };

  function syncTimelineEvents() {
    if (!window.VisionSeek) return;
    const fps = Number((state.analyticsData && state.analyticsData.video_info && state.analyticsData.video_info.fps) || 30);
    const lineEvents = ((state.savedLineResult && state.savedLineResult.events) || []).map((ev) => ({
      ...ev,
      zone_name: "Entry/Exit Line",
      event: ev.direction,
      timestamp_sec: Number(ev.frame_index || 0) / fps,
    }));
    const merged = [...lineEvents, ...(state.zoneEvents || [])];
    window.VisionSeek.setEvents(merged);
  }

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const views = {
    home: $("view-home"),
    upload: $("view-upload"),
    results: $("view-results"),
    analytics: $("view-analytics"),
    tracking: $("view-tracking"),
    zones: $("view-zones"),
    history: $("view-history"),
    settings: $("view-settings"),
  };

  // Theme toggle (defaults to light to match VisionTrack design)
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("visiontrack_theme_v2", theme);
    const isDark = theme === "dark";
    if ($("themeIcon")) $("themeIcon").textContent = isDark ? "☀️" : "🌙";
    if ($("themeLabel")) $("themeLabel").textContent = isDark ? "Light" : "Dark";
    if (state.analyticsData) {
      renderCharts(state.analyticsData);
      renderDashboardChart(state.analyticsData);
    }
  }

  function initTheme() {
    const saved = localStorage.getItem("visiontrack_theme_v2") || "light";
    applyTheme(saved);
    const toggleFn = () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      applyTheme(current === "dark" ? "light" : "dark");
    };
    if ($("themeToggleBtn")) $("themeToggleBtn").addEventListener("click", toggleFn);
    if ($("settingsThemeBtn")) $("settingsThemeBtn").addEventListener("click", toggleFn);
  }

  // Mobile sidebar drawer
  function setSidebarOpen(open) {
    const sidebar = $("appSidebar");
    const backdrop = $("sidebarBackdrop");
    const openBtn = $("sidebarOpenBtn");
    if (!sidebar) return;
    sidebar.classList.toggle("open", open);
    if (backdrop) backdrop.classList.toggle("hidden", !open);
    if (openBtn) openBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  // Error & DB status banners
  function showError(message) {
    if ($("globalErrorText")) $("globalErrorText").textContent = message;
    if ($("globalErrorBanner")) $("globalErrorBanner").classList.remove("hidden");
  }

  function clearError() {
    if ($("globalErrorBanner")) $("globalErrorBanner").classList.add("hidden");
    if ($("globalErrorText")) $("globalErrorText").textContent = "";
  }

  function updateDbBanner(connected, errorMsg) {
    const pill = $("dbStatusPill");
    const text = $("dbStatusText");
    const banner = $("dbAlertBanner");
    const settingsSummary = $("settingsDbSummary");
    const notifBody = $("notifPopoverBody");

    if (connected) {
      if (pill) {
        pill.classList.remove("down");
        pill.classList.add("ok");
      }
      if (text) text.textContent = "Connected";
      if (banner) banner.classList.add("hidden");
      if (settingsSummary) settingsSummary.textContent = "PostgreSQL connected and persisting job history.";
      if (notifBody) notifBody.textContent = "PostgreSQL connected. YOLOv8n + BoT-SORT pipeline ready.";
    } else {
      if (pill) {
        pill.classList.remove("ok");
        pill.classList.add("down");
      }
      if (text) text.textContent = "Offline";
      if (errorMsg) {
        if ($("dbAlertText")) $("dbAlertText").textContent = errorMsg;
        if (banner) banner.classList.remove("hidden");
        if (settingsSummary) settingsSummary.textContent = `Offline: ${errorMsg}`;
        if (notifBody) notifBody.textContent = `PostgreSQL offline — running in local disk fallback mode.`;
      }
    }
  }

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await window.safeParseJson(res, "Health check failed");
      updateDbBanner(Boolean(data.db_connected), data.db_error);
    } catch {
      updateDbBanner(false, "Unable to reach backend health endpoint.");
    }
  }

  // Accessible tablists (tabs + hidden="until-found" + beforematch)
  function initTablist(tablistId, onSelect) {
    const list = $(tablistId);
    if (!list) return;
    const tabs = Array.from(list.querySelectorAll('[role="tab"]'));
    const panels = tabs
      .map((t) => $(t.dataset.tabPanel))
      .filter(Boolean);

    function selectTab(targetTab) {
      tabs.forEach((tab) => {
        const active = tab === targetTab;
        tab.setAttribute("aria-selected", active ? "true" : "false");
        tab.toggleAttribute("focusgroupstart", active);
        const panel = $(tab.dataset.tabPanel);
        if (panel) {
          if (active) {
            panel.removeAttribute("hidden");
            panel.setAttribute("tabindex", "0");
          } else {
            panel.setAttribute("hidden", "until-found");
            panel.removeAttribute("tabindex");
          }
        }
      });
      targetTab.scrollIntoView({ block: "nearest", inline: "nearest" });
      if (onSelect) onSelect(targetTab);
      window.dispatchEvent(new Event("resize"));
    }

    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => selectTab(tab));
      tab.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") {
          e.preventDefault();
          const next = tabs[(idx + 1) % tabs.length];
          next.focus();
          selectTab(next);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
          prev.focus();
          selectTab(prev);
        }
      });
    });

    panels.forEach((panel) => {
      panel.addEventListener("beforematch", () => {
        const matchingTab = tabs.find((t) => t.dataset.tabPanel === panel.id);
        if (matchingTab) selectTab(matchingTab);
      });
    });
  }

  // View navigation
  async function showView(viewName) {
    const needsJob = ["results", "analytics", "tracking", "zones"].includes(viewName);
    if (needsJob && !state.currentJobId) {
      const latestCompleted = (state.historyItems || []).find((i) => i.status === "completed");
      if (latestCompleted) {
        await loadAndShowResults(latestCompleted.job_id, viewName);
        return;
      }
    }

    Object.entries(views).forEach(([name, el]) => {
      if (!el) return;
      el.classList.toggle("hidden", name !== viewName);
      el.classList.toggle("active", name === viewName);
    });
    document.querySelectorAll(".sidebar-nav .nav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    setSidebarOpen(false);
    if (viewName === "history" || viewName === "home") {
      loadHistory();
    }
    requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
  }

  // Formatting utilities
  function formatBytes(bytes) {
    if (!bytes && bytes !== 0) return "-";
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatDuration(sec) {
    if (sec === null || sec === undefined) return "-";
    return `${Number(sec).toFixed(1)} s`;
  }

  function formatDateShort(iso) {
    if (!iso) return "-";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // Dashboard status ring helper
  function setDashboardStatus(pct, label, subtitle) {
    const safePct = Math.max(0, Math.min(100, Number(pct || 0)));
    const circ = 2 * Math.PI * 48; // 301.59
    const ring = $("dashStatusRingFill");
    if (ring) {
      ring.style.strokeDasharray = circ.toFixed(2);
      ring.style.strokeDashoffset = (circ * (1 - safePct / 100)).toFixed(2);
    }
    if ($("dashStatusPct")) $("dashStatusPct").textContent = `${Math.round(safePct)}%`;
    if ($("dashStatusLabel")) $("dashStatusLabel").textContent = label || "Ready";
    if ($("dashStatusDuration")) $("dashStatusDuration").textContent = subtitle || "";
  }

  function renderDashboardChart(analytics) {
    const canvas = $("dashOverviewChart");
    if (!canvas || typeof Chart === "undefined") return;
    if (state.charts.dashOverview) {
      state.charts.dashOverview.destroy();
      state.charts.dashOverview = null;
    }

    const isDark = (document.documentElement.getAttribute("data-theme") || "light") === "dark";
    const textColor = isDark ? "#cbd5e1" : "#646c88";
    const gridColor = isDark ? "rgba(148,163,184,0.14)" : "rgba(24,28,50,0.07)";

    const timeline = (analytics && analytics.objects_over_time) || {};
    const labels = (timeline.timestamps_sec || []).map((t) => `${t}s`);
    const counts = timeline.counts || [];
    const objs = (analytics && analytics.objects) || [];
    const total = Math.max(1, objs.length);
    const vehicleRatio = objs.filter((o) => ["car", "motorcycle", "bus", "truck"].includes(o.class_name)).length / total;
    const humanRatio = objs.filter((o) => o.class_name === "person").length / total;
    const motoRatio = objs.filter((o) => o.class_name === "motorcycle").length / total;

    state.charts.dashOverview = new Chart(canvas, {
      type: "line",
      data: {
        labels: labels.length ? labels : ["0s", "5s", "10s", "15s", "20s"],
        datasets: [
          {
            label: "Vehicles",
            data: counts.length ? counts.map((c) => Math.round(c * vehicleRatio)) : [0, 0, 0, 0, 0],
            borderColor: "#3b82f6",
            backgroundColor: "rgba(59, 130, 246, 0.14)",
            fill: true,
            tension: 0.35,
            pointRadius: 0,
          },
          {
            label: "Humans",
            data: counts.length ? counts.map((c) => Math.round(c * humanRatio)) : [0, 0, 0, 0, 0],
            borderColor: "#10b981",
            backgroundColor: "rgba(16, 185, 129, 0.12)",
            fill: true,
            tension: 0.35,
            pointRadius: 0,
          },
          {
            label: "Motorcycles",
            data: counts.length ? counts.map((c) => Math.round(c * motoRatio)) : [0, 0, 0, 0, 0],
            borderColor: "#f59e0b",
            backgroundColor: "rgba(245, 158, 11, 0.1)",
            fill: true,
            tension: 0.35,
            pointRadius: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: textColor, boxWidth: 10, usePointStyle: true } } },
        scales: {
          x: { ticks: { maxTicksLimit: 7, color: textColor }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { precision: 0, color: textColor }, grid: { color: gridColor } },
        },
      },
    });
  }

  function syncDashboardFromData(data, analytics) {
    const stats = (analytics && analytics.statistics) || {};
    const info = (analytics && analytics.video_info) || data.video_info || {};
    if ($("dashTotalVehicles")) $("dashTotalVehicles").textContent = stats.vehicles ?? 0;
    if ($("dashHumans")) $("dashHumans").textContent = stats.humans ?? 0;
    if ($("dashMotorcycles")) $("dashMotorcycles").textContent = stats.motorcycles ?? 0;
    if ($("dashBuses")) $("dashBuses").textContent = stats.buses ?? 0;
    if ($("dashTrucks")) $("dashTrucks").textContent = stats.trucks ?? 0;

    const dashVid = $("dashLiveVideo");
    const placeholder = $("dashVideoPlaceholder");
    if (dashVid && data.video_stream_url) {
      if (dashVid.dataset.jobId !== data.job_id) {
        dashVid.dataset.jobId = data.job_id;
        dashVid.src = `${data.video_stream_url}?t=${Date.now()}`;
        dashVid.load();
      }
      dashVid.classList.remove("hidden");
      if (placeholder) placeholder.classList.add("hidden");
    }

    const procTime = info.processing_time_seconds !== undefined ? `in ${Number(info.processing_time_seconds).toFixed(2)} seconds` : "Completed";
    setDashboardStatus(100, "Analysis Completed", procTime);
    renderDashboardChart(analytics);
  }

  // Upload & Validation
  function validateClientFile(file) {
    const name = (file.name || "").toLowerCase();
    const ext = name.includes(".") ? name.slice(name.lastIndexOf(".")) : "";
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      return `Unsupported file type '${ext || "unknown"}'. Allowed formats: MP4, AVI, MOV.`;
    }
    if (file.size <= 0) {
      return "Selected file is empty (0 bytes).";
    }
    if (file.size > MAX_SIZE_BYTES) {
      return `File size (${formatBytes(file.size)}) exceeds the 100 MB limit.`;
    }
    return null;
  }

  function resetUploadUI() {
    stopPolling();
    if (state.uploadController) {
      state.uploadController.abort();
      state.uploadController = null;
    }
    if (state.isStarting && state.currentJobId) {
      fetch(`/api/cancel/${encodeURIComponent(state.currentJobId)}`, { method: "POST" }).catch(() => {});
    }
    state.currentJobId = null;
    state.currentStatus = null;
    state.isStarting = false;
    $("fileInput").value = "";
    $("uploadSpinner").classList.add("hidden");
    $("metadataPanel").classList.add("hidden");
    $("progressPanel").classList.add("hidden");
    $("startAnalysisBtn").disabled = false;
    if ($("cancelProcessingBtn")) $("cancelProcessingBtn").disabled = false;
  }

  function cancelUpload() {
    if (state.uploadController) {
      state.uploadController.abort();
      state.uploadController = null;
    }
    $("uploadSpinner").classList.add("hidden");
    $("fileInput").value = "";
    showError("Video upload cancelled. You can select another file.");
  }

  async function cancelProcessing() {
    const jobId = state.currentJobId;
    stopPolling();
    if ($("cancelProcessingBtn")) $("cancelProcessingBtn").disabled = true;
    if (jobId) {
      try {
        await fetch(`/api/cancel/${encodeURIComponent(jobId)}`, { method: "POST" });
      } catch {
        // Ignore network error during cancellation
      }
    }
    state.isStarting = false;
    state.currentStatus = "cancelled";
    $("progressStatusTitle").textContent = "Processing Cancelled";
    $("progressMsg").textContent = "Cancelled by user. You can restart or upload a new video.";
    $("startAnalysisBtn").disabled = false;
  }

  function renderUploadQualityReport(report) {
    const wrap = $("uploadQualityReport");
    const text = $("uploadQualityText");
    if (!wrap || !text) return;
    wrap.classList.remove("hidden");
    if (report.available === false) {
      text.textContent = report.error || "Video quality report is unavailable.";
      return;
    }
    const issues = Array.isArray(report.issues) && report.issues.length
      ? report.issues.join(", ")
      : "No major issues detected";
    text.textContent =
      `Score ${report.overall_score ?? "-"} / 100 · ${issues}. ${report.recommendation || ""}`;
  }

  async function handleFileSelected(file) {
    clearError();
    if (!file) return;

    const clientErr = validateClientFile(file);
    if (clientErr) {
      showError(clientErr);
      return;
    }

    resetUploadUI();
    $("uploadSpinner").classList.remove("hidden");
    const controller = new AbortController();
    state.uploadController = controller;

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/upload", {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });
      const data = await window.safeParseJson(res, "Video upload failed");
      if (!res.ok) {
        throw new Error(data.detail || "Video upload failed.");
      }

      updateDbBanner(Boolean(data.db_connected), data.db_error);

      state.currentJobId = data.job_id;
      state.currentStatus = data.status;

      $("metaFilename").textContent = data.filename;
      $("metaSize").textContent = formatBytes(data.file_size_bytes);
      $("metaDuration").textContent = formatDuration(data.duration_seconds);
      $("metaResolution").textContent =
        data.original_width !== data.width
          ? `${data.original_width}×${data.original_height} (resized to ${data.width}×${data.height})`
          : `${data.width}×${data.height}`;
      if ($("automaticEnhancementToggle")) {
        $("automaticEnhancementToggle").checked = Boolean(
          data.automatic_enhancement_default
        );
      }
      renderUploadQualityReport(data.quality_report || {});

      $("metadataPanel").classList.remove("hidden");
    } catch (err) {
      if (err && err.name === "AbortError") return;
      showError(err.message || "Failed to upload video.");
    } finally {
      if (state.uploadController === controller) {
        state.uploadController = null;
      }
      $("uploadSpinner").classList.add("hidden");
    }
  }

  // Background Analysis & Progress Polling
  function stopPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function updateProgressUI(pct, message, stage) {
    const safePct = Math.max(0, Math.min(100, Number(pct || 0)));
    $("progressPctText").textContent = `${safePct.toFixed(1)}%`;
    $("progressFill").style.width = `${safePct}%`;
    $("progressTrack").setAttribute("aria-valuenow", String(Math.round(safePct)));
    $("progressMsg").textContent = message || "Processing...";
    if (stage) $("progressStatusTitle").textContent = `${stage}...`;
    setDashboardStatus(safePct, stage || "Processing...", message || "Running YOLOv8n + BoT-SORT");
  }

  async function startAnalysis() {
    clearError();
    if (!state.currentJobId) {
      showError("Please upload or choose a video first.");
      return;
    }
    if (state.isStarting) return;

    state.isStarting = true;
    $("startAnalysisBtn").disabled = true;
    if ($("cancelProcessingBtn")) $("cancelProcessingBtn").disabled = false;
    $("progressPanel").classList.remove("hidden");
    $("progressStatusTitle").textContent = "Processing Video...";
    updateProgressUI(0, "Starting background analysis...");

    const frameSkip = Number($("frameSkipSelect").value || 2);
    const imgsz = $("imgszSelect") ? Number($("imgszSelect").value || 480) : 480;
    const conf = $("confRangeInput")
      ? Number($("confRangeInput").value || 0.25)
      : Number($("confSelect").value || 0.25);

    try {
      const res = await fetch(`/api/start/${encodeURIComponent(state.currentJobId)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          frame_skip: frameSkip,
          conf,
          imgsz,
          automatic_enhancement: $("automaticEnhancementToggle")
            ? $("automaticEnhancementToggle").checked
            : true,
        }),
      });
      const data = await window.safeParseJson(res, "Unable to start analysis");
      if (!res.ok) {
        throw new Error(data.detail || "Unable to start analysis.");
      }
      updateDbBanner(Boolean(data.db_connected), data.db_error);
      beginPolling(state.currentJobId);
    } catch (err) {
      $("progressPanel").classList.add("hidden");
      $("startAnalysisBtn").disabled = false;
      state.isStarting = false;
      showError(err.message || "Failed to start analysis.");
    }
  }

  function beginPolling(jobId) {
    stopPolling();
    let consecutiveErrors = 0;
    const poll = async () => {
      try {
        const res = await fetch(`/api/status/${encodeURIComponent(jobId)}`);
        const data = await window.safeParseJson(res, "Failed to read job status");
        if (!res.ok) {
          throw new Error(data.detail || "Failed to read job status.");
        }
        consecutiveErrors = 0;
        updateDbBanner(Boolean(data.db_connected), data.db_error);
        updateProgressUI(data.progress, data.progress_message, data.stage);

        if (data.status === "completed") {
          stopPolling();
          state.isStarting = false;
          await loadAndShowResults(jobId);
        } else if (data.status === "cancelled") {
          stopPolling();
          state.isStarting = false;
          $("progressStatusTitle").textContent = "Processing Cancelled";
          $("startAnalysisBtn").disabled = false;
          if ($("cancelProcessingBtn")) $("cancelProcessingBtn").disabled = true;
        } else if (data.status === "failed") {
          stopPolling();
          state.isStarting = false;
          $("progressStatusTitle").textContent = "Processing Failed";
          $("startAnalysisBtn").disabled = false;
          if ($("cancelProcessingBtn")) $("cancelProcessingBtn").disabled = true;
          showError(data.error || "Video processing failed.");
        }
      } catch (err) {
        consecutiveErrors += 1;
        if (consecutiveErrors < 4) {
          $("progressMsg").textContent = `Reconnecting to server (${consecutiveErrors}/3)...`;
          return;
        }
        stopPolling();
        state.isStarting = false;
        $("startAnalysisBtn").disabled = false;
        if ($("cancelProcessingBtn")) $("cancelProcessingBtn").disabled = true;
        showError(err.message || "Lost connection while polling job status.");
      }
    };

    poll();
    state.pollTimer = setInterval(poll, 1200);
  }

  // Charts
  function destroyCharts() {
    ["vehicleDist", "classBar", "direction", "timeline"].forEach((key) => {
      if (state.charts[key]) {
        state.charts[key].destroy();
        state.charts[key] = null;
      }
    });
  }

  function renderVehicleDistChart(stats, textColor) {
    const canvas = $("vehicleDistributionChart");
    const legendEl = $("vehicleDistLegend");
    if (!canvas || typeof Chart === "undefined") return;

    const segments = [
      { label: "Cars", value: Number(stats.cars || 0), color: "#3b82f6" },
      { label: "Humans", value: Number(stats.humans || 0), color: "#10b981" },
      { label: "Motorcycles", value: Number(stats.motorcycles || 0), color: "#f59e0b" },
      { label: "Buses", value: Number(stats.buses || 0), color: "#7c3aed" },
      { label: "Trucks", value: Number(stats.trucks || 0), color: "#06b6d4" },
    ];
    const sum = segments.reduce((acc, s) => acc + s.value, 0);
    if ($("doughnutTotalLabel")) {
      $("doughnutTotalLabel").textContent = stats.total_unique_objects ?? sum;
    }

    if (legendEl) {
      legendEl.innerHTML = segments
        .map(
          (s) =>
            `<li><span class="legend-left"><span class="legend-dot" style="background:${s.color}"></span>${s.label}</span><strong>${s.value}</strong></li>`
        )
        .join("");
    }

    state.charts.vehicleDist = new Chart(canvas, {
      type: "doughnut",
      data: {
        labels: segments.map((s) => s.label),
        datasets: [
          {
            data: sum > 0 ? segments.map((s) => s.value) : [1],
            backgroundColor: sum > 0 ? segments.map((s) => s.color) : ["#e2e8f0"],
            borderWidth: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "68%",
        plugins: {
          legend: { display: false },
          tooltip: { enabled: sum > 0 },
        },
      },
    });
  }

  function renderCharts(analytics) {
    if (typeof Chart === "undefined") return;
    destroyCharts();

    const isDark = (document.documentElement.getAttribute("data-theme") || "light") === "dark";
    const textColor = isDark ? "#cbd5e1" : "#475569";
    const gridColor = isDark ? "rgba(148,163,184,0.16)" : "rgba(24,28,50,0.08)";

    const stats = analytics.statistics || {};
    renderVehicleDistChart(stats, textColor);

    const classCounts = stats.class_counts || {};
    const detectedOnly = Object.entries(classCounts).filter(([, v]) => v > 0);
    const classLabels = (detectedOnly.length ? detectedOnly : Object.entries(classCounts)).map(([k]) => k);
    const classValues = (detectedOnly.length ? detectedOnly : Object.entries(classCounts)).map(([, v]) => v);

    if ($("classBarChart")) {
      state.charts.classBar = new Chart($("classBarChart"), {
        type: "bar",
        data: {
          labels: classLabels,
          datasets: [{
            label: "Unique Count",
            data: classValues,
            backgroundColor: "#6d5dfc",
            borderRadius: 6,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { ticks: { color: textColor }, grid: { display: false } },
            y: { beginAtZero: true, ticks: { precision: 0, color: textColor }, grid: { color: gridColor } },
          },
        },
      });
    }

    const dirCounts = stats.direction_counts || {};
    if ($("directionChart")) {
      state.charts.direction = new Chart($("directionChart"), {
        type: "bar",
        data: {
          labels: Object.keys(dirCounts),
          datasets: [{
            label: "Objects",
            data: Object.values(dirCounts),
            backgroundColor: "#3b82f6",
            borderRadius: 6,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { ticks: { color: textColor }, grid: { display: false } },
            y: { beginAtZero: true, ticks: { precision: 0, color: textColor }, grid: { color: gridColor } },
          },
        },
      });
    }

    const timeline = analytics.objects_over_time || {};
    if ($("timelineChart")) {
      state.charts.timeline = new Chart($("timelineChart"), {
        type: "line",
        data: {
          labels: (timeline.timestamps_sec || []).map((t) => `${t}s`),
          datasets: [{
            label: "Active Objects in Frame",
            data: timeline.counts || [],
            borderColor: "#5b46e5",
            backgroundColor: "rgba(91, 70, 229, 0.14)",
            fill: true,
            tension: 0.3,
            pointRadius: 1.5,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          onClick: (_evt, elements) => {
            if (!elements || elements.length === 0 || !window.VisionSeek) return;
            const idx = elements[0].index;
            const fIdx = (timeline.frame_indices || [])[idx];
            if (fIdx !== undefined) {
              window.VisionSeek.seekToFrame(fIdx, null, true);
            }
          },
          plugins: { legend: { labels: { color: textColor } } },
          scales: {
            x: { ticks: { maxTicksLimit: 10, color: textColor }, grid: { display: false } },
            y: { beginAtZero: true, ticks: { precision: 0, color: textColor }, grid: { color: gridColor } },
          },
        },
      });
    }
  }

  function loadSnapshotImage(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Failed to load frame snapshot."));
      img.src = `${url}?t=${Date.now()}`;
    });
  }

  function drawTrackSnapshot(trackId) {
    const canvas = $("trackSnapshotCanvas");
    const img = state.snapshotImage;
    if (!canvas || !img) return;

    canvas.width = img.naturalWidth || 640;
    canvas.height = img.naturalHeight || 360;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    const objs = (state.analyticsData && state.analyticsData.objects) || [];
    const obj = objs.find((o) => String(o.track_id) === String(trackId));

    if (!obj) {
      $("trkClass").textContent = "-";
      $("trkFrames").textContent = "-";
      $("trkDisp").textContent = "-";
      $("trkPath").textContent = "-";
      $("trkDir").textContent = "-";
      $("trkConf").textContent = "-";
      return;
    }

    $("trkClass").textContent = obj.class_name;
    $("trkFrames").textContent = `${obj.first_frame} → ${obj.last_frame} (${obj.frame_count} frames)`;
    $("trkDisp").textContent = `${obj.displacement_px} pixels`;
    $("trkPath").textContent = `${obj.path_length_px} pixels`;
    $("trkDir").textContent = obj.dominant_direction;
    $("trkConf").textContent = `${(Number(obj.avg_confidence || 0) * 100).toFixed(1)}%`;

    const pts = obj.trajectory || [];
    if (pts.length >= 2) {
      ctx.save();
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#7c3aed";
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i += 1) {
        ctx.lineTo(pts[i][0], pts[i][1]);
      }
      ctx.stroke();

      ctx.fillStyle = "#10b981";
      ctx.beginPath();
      ctx.arc(pts[0][0], pts[0][1], 6, 0, Math.PI * 2);
      ctx.fill();

      const last = pts[pts.length - 1];
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.arc(last[0], last[1], 7, 0, Math.PI * 2);
      ctx.fill();

      ctx.font = "bold 14px sans-serif";
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = 3;
      const tag = `#${obj.track_id} ${obj.class_name} (${obj.dominant_direction})`;
      const tx = Math.min(canvas.width - 180, Math.max(8, last[0] + 10));
      const ty = Math.max(20, last[1] - 10);
      ctx.strokeText(tag, tx, ty);
      ctx.fillText(tag, tx, ty);
      ctx.restore();
    } else if (pts.length === 1) {
      ctx.fillStyle = "#10b981";
      ctx.beginPath();
      ctx.arc(pts[0][0], pts[0][1], 6, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function populateTrackSelector(objects) {
    const sel = $("trackSelect");
    const predSel = $("predictionTrackSelect");
    sel.innerHTML = "";
    if (predSel) predSel.innerHTML = "";
    if (!objects || objects.length === 0) {
      sel.innerHTML = `<option value="">No tracked objects</option>`;
      if (predSel) predSel.innerHTML = `<option value="">No tracked objects</option>`;
      drawTrackSnapshot("");
      return;
    }

    objects.forEach((obj) => {
      const label = `#${obj.track_id} — ${obj.class_name} (${obj.dominant_direction}, ${obj.displacement_px} px)`;
      const opt = document.createElement("option");
      opt.value = String(obj.track_id);
      opt.textContent = label;
      sel.appendChild(opt);

      if (predSel) {
        const pOpt = document.createElement("option");
        pOpt.value = String(obj.track_id);
        pOpt.textContent = label;
        predSel.appendChild(pOpt);
      }
    });
    sel.value = String(objects[0].track_id);
    if (predSel) predSel.value = String(objects[0].track_id);
    drawTrackSnapshot(objects[0].track_id);
  }

  let predTimer = null;
  function schedulePredictionUpdate(delayMs = 180) {
    if (predTimer) clearTimeout(predTimer);
    predTimer = setTimeout(() => fetchAndRenderPrediction(), delayMs);
  }

  async function fetchAndRenderPrediction() {
    if (!state.currentJobId) return;
    const toggle = $("predictionToggle");
    const predSel = $("predictionTrackSelect");
    const slider = $("predictionHorizonSlider");
    const statusEl = $("predictionStatusText");
    const alertEl = $("predictionZoneAlert");

    const enabled = toggle ? toggle.checked : true;
    if (window.VisionSeek) window.VisionSeek.setPredictionEnabled(enabled);

    const tid = predSel && predSel.value;
    const horizon = slider ? Number(slider.value || 2.0) : 2.0;
    if ($("predictionHorizonVal")) $("predictionHorizonVal").textContent = `${horizon.toFixed(1)}s`;

    if ($("downloadPdfBtn") && tid) {
      $("downloadPdfBtn").href = `/api/analytics/${encodeURIComponent(state.currentJobId)}/report.pdf?predict_track_id=${encodeURIComponent(tid)}&horizon=${encodeURIComponent(horizon)}`;
    }

    if (!enabled || !tid) {
      if (window.VisionSeek) window.VisionSeek.setPrediction(null);
      if (alertEl) alertEl.classList.add("hidden");
      if (statusEl) statusEl.textContent = enabled ? "Select a track ID for trajectory prediction." : "Prediction overlay hidden.";
      return;
    }

    const currTime = window.VisionSeek ? window.VisionSeek.getCurrentTime() : 0;
    try {
      const res = await fetch(
        `/api/analysis/${encodeURIComponent(state.currentJobId)}/prediction?track_id=${encodeURIComponent(tid)}&time=${encodeURIComponent(currTime.toFixed(3))}&horizon=${encodeURIComponent(horizon)}`
      );
      const data = await window.safeParseJson(res, "Prediction failed");
      if (!res.ok) throw new Error(data.detail || "Prediction failed.");

      if (window.VisionSeek) window.VisionSeek.setPrediction(data);
      if (!data.has_prediction) {
        statusEl.textContent = data.message || "No prediction available at current timestamp.";
        if (alertEl) alertEl.classList.add("hidden");
        return;
      }

      const acc = data.accuracy || {};
      const accTxt = acc.available
        ? ` | Est. avg error: ${acc.avg_error_px} px (${acc.num_points} pts)`
        : "";
      statusEl.textContent = `${data.label} (${data.method}) • Velocity: ${data.velocity_px_per_sec} px/s${accTxt}`;

      const zEntries = data.predicted_zone_entries || [];
      if (alertEl) {
        if (zEntries.length > 0) {
          alertEl.textContent = zEntries.map((z) => z.message).join(" • ");
          alertEl.classList.remove("hidden");
        } else {
          alertEl.classList.add("hidden");
        }
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = err.message || "Unable to compute prediction.";
    }
  }

  function drawEntryExitCanvas() {
    const canvas = $("entryExitCanvas");
    const img = state.snapshotImage;
    if (!canvas || !img) return;

    canvas.width = img.naturalWidth || 640;
    canvas.height = img.naturalHeight || 360;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    const pts = state.linePoints;
    if (pts.length >= 1) {
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.arc(pts[0].x, pts[0].y, 6, 0, Math.PI * 2);
      ctx.fill();
    }
    if (pts.length === 2) {
      ctx.save();
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      ctx.lineTo(pts[1].x, pts[1].y);
      ctx.stroke();

      ctx.fillStyle = "#10b981";
      ctx.beginPath();
      ctx.arc(pts[1].x, pts[1].y, 6, 0, Math.PI * 2);
      ctx.fill();

      const mx = (pts[0].x + pts[1].x) / 2;
      const my = (pts[0].y + pts[1].y) / 2;
      const dx = pts[1].x - pts[0].x;
      const dy = pts[1].y - pts[0].y;
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len;
      const ny = dx / len;

      ctx.font = "bold 14px sans-serif";
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#000000";
      ctx.fillStyle = "#4ade80";
      ctx.strokeText("IN side", mx + nx * 24 - 22, my + ny * 24);
      ctx.fillText("IN side", mx + nx * 24 - 22, my + ny * 24);

      ctx.fillStyle = "#f87171";
      ctx.strokeText("OUT side", mx - nx * 24 - 26, my - ny * 24);
      ctx.fillText("OUT side", mx - nx * 24 - 26, my - ny * 24);
      ctx.restore();
    }
  }

  function renderEntryExitStats(result) {
    state.savedLineResult = result;
    const tbody = $("ioClassTableBody");
    const eventsBody = $("lineEventsTableBody");
    if (!result) {
      $("ioInCount").textContent = "0";
      $("ioOutCount").textContent = "0";
      $("ioNetCount").textContent = "0";
      tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">Draw a line on the frame to compute crossings.</td></tr>`;
      if (eventsBody) eventsBody.innerHTML = `<tr><td colspan="4" class="empty-cell">No crossing events yet.</td></tr>`;
      return;
    }

    $("ioInCount").textContent = result.total_in ?? 0;
    $("ioOutCount").textContent = result.total_out ?? 0;
    $("ioNetCount").textContent = result.net ?? 0;

    const byCls = result.by_class || {};
    const entries = Object.entries(byCls);
    tbody.innerHTML = "";
    if (entries.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">No objects crossed this line.</td></tr>`;
    } else {
      entries.forEach(([cls, counts]) => {
        const tr = document.createElement("tr");
        const cin = counts.in || 0;
        const cout = counts.out || 0;
        tr.innerHTML = `
          <td style="text-transform: capitalize;"><strong>${cls}</strong></td>
          <td>${cin}</td>
          <td>${cout}</td>
          <td>${cin - cout}</td>
        `;
        tbody.appendChild(tr);
      });
    }

    if (eventsBody) {
      const evs = result.events || [];
      eventsBody.innerHTML = "";
      if (evs.length === 0) {
        eventsBody.innerHTML = `<tr><td colspan="4" class="empty-cell">No crossing events yet.</td></tr>`;
      } else {
        const fps = Number((state.analyticsData && state.analyticsData.video_info && state.analyticsData.video_info.fps) || 30);
        evs.forEach((ev) => {
          const tr = document.createElement("tr");
          tr.className = "clickable-row";
          const tSec = (Number(ev.frame_index || 0) / fps).toFixed(2);
          tr.innerHTML = `
            <td>f${ev.frame_index} (${tSec}s)</td>
            <td><strong>#${ev.track_id}</strong></td>
            <td style="text-transform:capitalize">${ev.class_name}</td>
            <td>${ev.direction}</td>
          `;
          tr.addEventListener("click", () => {
            if (window.VisionSeek) window.VisionSeek.seekToFrame(ev.frame_index, ev.track_id, true);
          });
          eventsBody.appendChild(tr);
        });
      }
    }
    syncTimelineEvents();
  }

  async function computeEntryExitForLine() {
    if (!state.currentJobId || state.linePoints.length !== 2) return;
    const [p1, p2] = state.linePoints;
    try {
      const res = await fetch(`/api/analytics/${encodeURIComponent(state.currentJobId)}/entry-exit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y }),
      });
      const data = await window.safeParseJson(res, "Failed to compute line crossings");
      if (!res.ok) {
        throw new Error(data.detail || "Failed to compute line crossings.");
      }
      renderEntryExitStats(data);
      $("lineInstruction").textContent =
        `Line active: (${Math.round(p1.x)}, ${Math.round(p1.y)}) → (${Math.round(p2.x)}, ${Math.round(p2.y)}). Click Redraw Line to place a new line.`;
    } catch (err) {
      showError(err.message || "Line crossing computation failed.");
    }
  }

  function renderRecoveryQuality(report) {
    if (!report || report.available === false) {
      $("recoveryQualityScore").textContent = "Unavailable";
      $("recoveryQualityIssues").textContent = report && report.error
        ? report.error
        : "Quality analysis unavailable";
      $("recoveryQualityRecommendation").textContent = "-";
      $("recoveryQualityRates").textContent = "";
      return;
    }
    $("recoveryQualityScore").textContent = `${report.overall_score ?? "-"} / 100`;
    $("recoveryQualityIssues").textContent =
      (report.issues || []).join(", ") || "No major issues detected";
    $("recoveryQualityRecommendation").textContent = report.recommendation || "-";
    const rates = report.problem_frame_percentages || {};
    $("recoveryQualityRates").textContent = Object.entries(rates)
      .map(([name, value]) => `${name.replace(/_/g, " ")}: ${value}% of sampled frames`)
      .join(" · ");
  }

  function renderRecoveryVehicles(data) {
    const tbody = $("recoveryVehiclesBody");
    if (!tbody) return;
    state.recoveryData = data;
    renderRecoveryQuality(data.quality_report || {});
    $("recoveryEnhancementStatus").textContent = data.automatic_enhancement
      ? "Automatic enhancement enabled"
      : "Original-only OCR";
    const originalVideo = $("recoveryOriginalVideo");
    if (data.original_video_url && originalVideo.dataset.jobId !== data.job_id) {
      originalVideo.dataset.jobId = data.job_id;
      originalVideo.src = `${data.original_video_url}?t=${Date.now()}`;
      originalVideo.load();
    }

    tbody.innerHTML = "";
    const vehicles = data.vehicles || [];
    if (!vehicles.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No vehicles were tracked in this video.</td></tr>`;
      return;
    }
    vehicles.forEach((vehicle) => {
      const crops = vehicle.crops || [];
      const bestCrop = crops.slice().sort((a, b) =>
        Number((b.quality_metrics || {}).clarity_score || 0) -
        Number((a.quality_metrics || {}).clarity_score || 0)
      )[0];
      const firstEnhanced = bestCrop && Object.entries(bestCrop.enhanced_urls || {})[0];
      const cropPair = bestCrop
        ? `<div class="recovery-crop-pair">
            <figure><img src="${escapeHtml(bestCrop.original_url)}" alt="Original plate crop for vehicle ${vehicle.track_id}" loading="lazy" /><figcaption>Original · f${Number(bestCrop.frame)}</figcaption></figure>
            <figure>${firstEnhanced
              ? `<img src="${escapeHtml(firstEnhanced[1])}" alt="Enhanced OCR candidate for vehicle ${vehicle.track_id}" loading="lazy" /><figcaption>${escapeHtml(firstEnhanced[0])}</figcaption>`
              : `<span class="muted-inline">No enhanced variant</span>`}</figure>
          </div>`
        : `<span class="muted-inline">No plate crop saved</span>`;
      const status = vehicle.status || "Unable to recognize";
      const statusClass = status === "High confidence"
        ? "recovery-status-high"
        : status === "Needs review"
          ? "recovery-status-review"
          : "recovery-status-none";
      const finalText = vehicle.final_text || "Unable to recognize";
      const confidence = vehicle.confidence == null
        ? "-"
        : `${(Number(vehicle.confidence) * 100).toFixed(1)}%`;
      const readings = (vehicle.readings || []).map((reading) =>
        `<li>f${Number(reading.frame)} · ${escapeHtml(reading.variant || "original")} · ${escapeHtml(reading.raw_text || "")} · ${(Number(reading.confidence || 0) * 100).toFixed(1)}%${reading.normalized ? " · normalized" : ""}</li>`
      ).join("");
      const row = document.createElement("tr");
      row.innerHTML = `
        <td><strong>#${Number(vehicle.track_id)}</strong><br /><span style="text-transform:capitalize">${escapeHtml(vehicle.vehicle_type)}</span></td>
        <td>${cropPair}</td>
        <td><strong>${escapeHtml(finalText)}</strong><br /><small>${confidence}</small>${vehicle.candidates && vehicle.candidates.length
          ? `<details><summary>Top candidates</summary><ul>${vehicle.candidates.map((candidate) => `<li>${escapeHtml(candidate.text)}</li>`).join("")}</ul></details>`
          : ""}</td>
        <td><span class="${statusClass}">${escapeHtml(status)}</span><br /><small>${crops.length} selected crop(s)</small></td>
        <td>
          <input class="inline-select recovery-review-input" value="${escapeHtml(vehicle.final_text || "")}" maxlength="16" aria-label="Manual plate for vehicle ${Number(vehicle.track_id)}" />
          <button class="btn btn-secondary btn-sm recovery-review-btn" data-track-id="${Number(vehicle.track_id)}" type="button">Save review</button>
          <details><summary>View all readings (${(vehicle.readings || []).length})</summary><ol>${readings || "<li>No usable OCR readings</li>"}</ol></details>
          ${vehicle.reviewed_by_user ? "<small>Human-reviewed; AI result retained.</small>" : ""}
        </td>`;
      tbody.appendChild(row);
    });

    tbody.querySelectorAll(".recovery-review-btn").forEach((button) => {
      button.addEventListener("click", async () => {
        const trackId = button.dataset.trackId;
        const input = button.parentElement.querySelector(".recovery-review-input");
        button.disabled = true;
        try {
          const response = await fetch(
            `/api/results/${encodeURIComponent(data.job_id)}/plates/${encodeURIComponent(trackId)}/review`,
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ manual_text: input.value }),
            }
          );
          const result = await window.safeParseJson(response, "Plate review failed");
          if (!response.ok) throw new Error(result.detail || "Plate review failed.");
          await fetchAndRenderRecovery(data.job_id);
        } catch (error) {
          showError(error.message || "Unable to save plate review.");
        } finally {
          button.disabled = false;
        }
      });
    });
  }

  async function fetchAndRenderRecovery(jobId) {
    try {
      const response = await fetch(`/api/results/${encodeURIComponent(jobId)}/recovery`);
      const data = await window.safeParseJson(response, "Recovery results failed");
      if (!response.ok) throw new Error(data.detail || "Recovery results failed.");
      renderRecoveryVehicles(data);
    } catch (error) {
      $("recoveryVehiclesBody").innerHTML =
        `<tr><td colspan="5" class="empty-cell">${escapeHtml(error.message || "Recovery results unavailable.")}</td></tr>`;
    }
  }

  function renderPlateBadge(obj) {
    if (!obj || !obj.plate_text) {
      return `<span class="muted-inline">Not detected</span>`;
    }
    const safePlate = escapeHtml(obj.plate_text);
    const uncertainBadge = obj.plate_uncertain
      ? ` <span class="badge badge-uncertain" title="Low confidence or non-standard plate format">uncertain</span>`
      : "";
    return `<span class="plate-pill">${safePlate}</span>${uncertainBadge}`;
  }

  function renderVehiclesPlatesTable(filterText = "") {
    const tbody = $("vehiclesPlatesTableBody");
    if (!tbody) return;
    const vehicleClasses = new Set(["car", "motorcycle", "bus", "truck"]);
    const vehicles =
      (state.analyticsData && Array.isArray(state.analyticsData.vehicles)
        ? state.analyticsData.vehicles
        : ((state.analyticsData && state.analyticsData.objects) || []).filter((o) =>
            vehicleClasses.has(o.class_name)
          )) || [];

    const query = filterText.trim().toLowerCase();
    const filtered = query
      ? vehicles.filter((v) => {
          return (
            String(v.track_id).includes(query) ||
            (v.class_name || "").toLowerCase().includes(query) ||
            (v.plate_text || "").toLowerCase().includes(query) ||
            (v.plate_view || "").toLowerCase().includes(query)
          );
        })
      : vehicles;

    tbody.innerHTML = "";
    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">No matching vehicles or plates.</td></tr>`;
      return;
    }

    const formatViewLabel = (view) => {
      if (view === "front+rear") return "Front &amp; Rear";
      if (view === "front") return "Front";
      if (view === "rear") return "Rear";
      if (view === "unknown") return "Auto";
      return "-";
    };

    const buildCropThumbs = (v) => {
      const thumbs = [];
      if (v.front_plate && v.front_plate.plate_image_url) {
        const ts = v.front_plate.timestamp_sec !== undefined && v.front_plate.timestamp_sec !== null
          ? ` @ ${Number(v.front_plate.timestamp_sec).toFixed(2)}s`
          : "";
        thumbs.push(
          `<div class="plate-crop-item"><img class="plate-thumb" src="${escapeHtml(v.front_plate.plate_image_url)}" alt="Front plate ${escapeHtml(v.front_plate.plate_text || v.track_id)}" loading="lazy" /><small class="muted-inline">Front${ts}</small></div>`
        );
      }
      if (v.rear_plate && v.rear_plate.plate_image_url) {
        const ts = v.rear_plate.timestamp_sec !== undefined && v.rear_plate.timestamp_sec !== null
          ? ` @ ${Number(v.rear_plate.timestamp_sec).toFixed(2)}s`
          : "";
        thumbs.push(
          `<div class="plate-crop-item"><img class="plate-thumb" src="${escapeHtml(v.rear_plate.plate_image_url)}" alt="Rear plate ${escapeHtml(v.rear_plate.plate_text || v.track_id)}" loading="lazy" /><small class="muted-inline">Rear${ts}</small></div>`
        );
      }
      if (thumbs.length > 0) {
        return `<div class="plate-crop-group">${thumbs.join("")}</div>`;
      }
      if (v.plate_image_url) {
        const ts = v.plate_timestamp_sec !== undefined && v.plate_timestamp_sec !== null
          ? `<small class="muted-inline">@ ${Number(v.plate_timestamp_sec).toFixed(2)}s</small>`
          : "";
        return `<div class="plate-crop-item"><img class="plate-thumb" src="${escapeHtml(v.plate_image_url)}" alt="Plate ${escapeHtml(v.plate_text || v.track_id)}" loading="lazy" />${ts}</div>`;
      }
      return `<span class="muted-inline">-</span>`;
    };

    filtered.forEach((v) => {
      const tr = document.createElement("tr");
      tr.className = "clickable-row";
      const confHtml =
        v.plate_confidence !== null && v.plate_confidence !== undefined
          ? `${(Number(v.plate_confidence) * 100).toFixed(1)}%`
          : "-";
      const viewHtml = v.plate_view
        ? `<span class="badge-view">${formatViewLabel(v.plate_view)}</span>`
        : `<span class="muted-inline">-</span>`;
      const cropHtml = buildCropThumbs(v);
      const firstSeen = Number(v.first_seen_sec ?? 0).toFixed(2);
      const lastSeen = Number(v.last_seen_sec ?? 0).toFixed(2);
      const onScreen = Number(v.time_on_screen_sec ?? 0).toFixed(2);

      tr.innerHTML = `
        <td><strong>#${v.track_id}</strong></td>
        <td style="text-transform: capitalize;">${escapeHtml(v.class_name)}</td>
        <td>${viewHtml}</td>
        <td>${renderPlateBadge(v)}</td>
        <td>${confHtml}</td>
        <td>${cropHtml}</td>
        <td>${firstSeen}s – ${lastSeen}s <small class="muted-inline">(f${v.first_frame}–f${v.last_frame})</small></td>
        <td>${onScreen}s</td>
      `;
      tr.addEventListener("click", () => {
        if (window.VisionSeek) {
          showView("results");
          window.VisionSeek.seekToFrame(v.first_frame, v.track_id, true);
        }
      });
      tbody.appendChild(tr);
    });
  }

  function renderPlateDetectionTable(filterText = "") {
    const tbody = $("plateDetectionTableBody");
    if (!tbody) return;

    const detections =
      (state.analyticsData && state.analyticsData.plate_detections) || [];
    const groups = new Map();
    detections.forEach((detection) => {
      const plateId = Number(detection.plate_id);
      if (!Number.isInteger(plateId) || plateId < 1) return;
      if (!groups.has(plateId)) groups.set(plateId, []);
      groups.get(plateId).push(detection);
    });

    const query = filterText.trim().toLowerCase();
    const filteredGroups = Array.from(groups.entries())
      .map(([plateId, rows]) => ({
        plateId,
        rows: rows.sort((a, b) => Number(a.frame) - Number(b.frame)),
      }))
      .filter(({ plateId, rows }) => {
        const latest = rows[rows.length - 1];
        return (
          !query ||
          `plate ${plateId}`.includes(query) ||
          `vehicle ${latest.vehicle_track_id}`.includes(query) ||
          String(latest.vehicle_track_id).includes(query) ||
          String(latest.vehicle_class || "").toLowerCase().includes(query)
        );
      })
      .sort((a, b) => a.plateId - b.plateId);

    tbody.innerHTML = "";
    if (filteredGroups.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No matching plate detections.</td></tr>`;
      return;
    }

    filteredGroups.forEach(({ plateId, rows }) => {
      const latest = rows[rows.length - 1];
      const first = rows[0];
      const history = rows
        .map((row) => {
          const timestamp = Number(row.timestamp_sec).toFixed(2);
          const confidence = (Number(row.confidence) * 100).toFixed(1);
          return `<li>f${Number(row.frame)} · ${timestamp}s · ${confidence}%</li>`;
        })
        .join("");
      const confidence = (Number(latest.confidence) * 100).toFixed(1);
      const crop = latest.crop_url
        ? `<img class="plate-thumb plate-detection-thumb" src="${escapeHtml(latest.crop_url)}" alt="Crop for Plate ${plateId}" loading="lazy" />`
        : `<span class="muted-inline">Crop unavailable</span>`;
      const vehicleLabel = `Vehicle ${latest.vehicle_track_id}`;
      const vehicleClass = latest.vehicle_class
        ? ` <small class="muted-inline">(${escapeHtml(latest.vehicle_class)})</small>`
        : "";

      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>Plate ${plateId}</strong></td>
        <td>${escapeHtml(vehicleLabel)}${vehicleClass}</td>
        <td>${crop}</td>
        <td>${confidence}%</td>
        <td>
          <details>
            <summary>${rows.length} detection${rows.length === 1 ? "" : "s"} · f${Number(first.frame)}–f${Number(latest.frame)}</summary>
            <ol class="plate-detection-history">${history}</ol>
          </details>
        </td>
      `;
      tbody.appendChild(tr);
    });
  }

  function renderTrackingTable(filterText = "") {
    const tbody = $("trackingTableBody");
    const objects = (state.analyticsData && state.analyticsData.objects) || [];
    const query = filterText.trim().toLowerCase();

    const filtered = query
      ? objects.filter((obj) => {
          return (
            String(obj.track_id).includes(query) ||
            (obj.class_name || "").toLowerCase().includes(query) ||
            (obj.category || "").toLowerCase().includes(query) ||
            (obj.plate_text || "").toLowerCase().includes(query) ||
            (obj.dominant_direction || "").toLowerCase().includes(query)
          );
        })
      : objects;

    tbody.innerHTML = "";
    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="10" class="empty-cell">No matching tracked objects.</td></tr>`;
      return;
    }

    filtered.forEach((obj) => {
      const tr = document.createElement("tr");
      tr.className = "clickable-row";
      const plateCell = obj.plate_text ? renderPlateBadge(obj) : `<span class="muted-inline">-</span>`;
      tr.innerHTML = `
        <td><strong>#${obj.track_id}</strong></td>
        <td style="text-transform: capitalize;">${obj.class_name}</td>
        <td style="text-transform: capitalize;">${obj.category}</td>
        <td>${plateCell}</td>
        <td>${obj.first_frame}–${obj.last_frame}</td>
        <td>${obj.displacement_px} pixels</td>
        <td>${obj.path_length_px} pixels</td>
        <td>${obj.dominant_direction}</td>
        <td>${(Number(obj.avg_confidence || 0) * 100).toFixed(1)}%</td>
        <td><button class="btn btn-secondary btn-sm inspect-track-btn" data-track-id="${obj.track_id}" type="button">Inspect</button></td>
      `;
      tr.addEventListener("click", (e) => {
        if (e.target.closest(".inspect-track-btn")) return;
        if (window.VisionSeek) {
          showView("results");
          window.VisionSeek.seekToFrame(obj.first_frame, obj.track_id, true);
        }
      });
      tbody.appendChild(tr);
    });

    tbody.querySelectorAll(".inspect-track-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tid = btn.dataset.trackId;
        $("trackSelect").value = tid;
        if ($("predictionTrackSelect")) $("predictionTrackSelect").value = tid;
        drawTrackSnapshot(tid);
        fetchAndRenderPrediction();
        $("trackSnapshotCanvas").scrollIntoView({ behavior: "smooth", block: "center" });
      });
    });
  }

  async function populateJobWorkspace(jobId) {
    const [resResult, resAnalytics] = await Promise.all([
      fetch(`/api/results/${encodeURIComponent(jobId)}`),
      fetch(`/api/analytics/${encodeURIComponent(jobId)}`),
    ]);

    const data = await window.safeParseJson(resResult, "Could not load results");
    if (!resResult.ok) throw new Error(data.detail || "Could not load results.");

    const analytics = await window.safeParseJson(resAnalytics, "Could not load analytics");
    if (!resAnalytics.ok) throw new Error(analytics.detail || "Could not load analytics.");

    updateDbBanner(Boolean(data.db_connected), data.db_error);
    state.analyticsData = analytics;
    state.currentJobId = jobId;

    const stats = analytics.statistics || {};
    const info = analytics.video_info || data.video_info || {};

    $("resultsSubtitle").textContent = `${data.filename} • Processed in ${info.processing_time_seconds ?? "-"}s (${info.processing_fps ?? "-"} fps)`;
    $("statTotalObjects").textContent = stats.total_unique_objects ?? 0;
    $("statHumans").textContent = stats.humans ?? 0;
    $("statCars").textContent = stats.cars ?? 0;
    $("statMotorcycles").textContent = stats.motorcycles ?? 0;
    $("statBuses").textContent = stats.buses ?? 0;
    $("statTrucks").textContent = stats.trucks ?? 0;
    $("statVehicles").textContent = stats.vehicles ?? 0;
    if ($("resKpiVehicles")) $("resKpiVehicles").textContent = stats.vehicles ?? 0;
    $("statAnimals").textContent = stats.animals ?? 0;

    if (stats.has_detections === false) {
      $("noDetectionsText").textContent = stats.message || "No target objects were detected in this video.";
      $("noDetectionsBanner").classList.remove("hidden");
    } else {
      $("noDetectionsBanner").classList.add("hidden");
    }

    const detected = stats.detected_classes || {};
    const breakdownEl = $("classBreakdownList");
    const mirrorBreakdownEl = $("analyticsClassBreakdownMirror");
    breakdownEl.innerHTML = "";
    const entries = Object.entries(detected);
    if (entries.length === 0) {
      breakdownEl.innerHTML = `<div class="class-row"><span>No detections</span><strong>0</strong></div>`;
    } else {
      entries.forEach(([cls, count]) => {
        const row = document.createElement("div");
        row.className = "class-row";
        row.innerHTML = `<span>${cls}</span><strong>${count}</strong>`;
        breakdownEl.appendChild(row);
      });
    }
    if (mirrorBreakdownEl) mirrorBreakdownEl.innerHTML = breakdownEl.innerHTML;

    const ids = stats.track_ids || [];
    $("trackIdListBox").textContent = ids.length ? ids.map((id) => `#${id}`).join(", ") : "None";

    const detailsHtml = `
      <dt>Processing Time</dt><dd>${info.processing_time_seconds ?? "-"} s</dd>
      <dt>Resolution</dt><dd>${info.width ?? "-"} × ${info.height ?? "-"}</dd>
      <dt>Duration</dt><dd>${formatDuration(info.duration_seconds)}</dd>
      <dt>Frames Processed</dt><dd>${info.processed_frames ?? "-"} / ${info.frame_count ?? "-"}</dd>
      <dt>Avg Displacement</dt><dd>${stats.avg_displacement_px ?? 0} px</dd>
      <dt>Processing Speed</dt><dd>${info.processing_fps ?? "-"} fps</dd>
    `;
    $("videoDetailsList").innerHTML = detailsHtml;
    if ($("analyticsStatsMirror")) $("analyticsStatsMirror").innerHTML = detailsHtml;

    const videoPlayer = $("resultVideoPlayer");
    videoPlayer.src = `${data.video_stream_url}?t=${Date.now()}`;
    videoPlayer.load();
    $("downloadVideoBtn").href = data.video_download_url;
    $("downloadPdfBtn").href = analytics.pdf_url;
    if ($("downloadCsvBtn") && analytics.csv_url) $("downloadCsvBtn").href = analytics.csv_url;
    if ($("downloadJsonBtn") && analytics.json_url) $("downloadJsonBtn").href = analytics.json_url;

    const heatmapSrc = `${analytics.heatmap_url}?t=${Date.now()}`;
    $("heatmapImage").src = heatmapSrc;
    if ($("analyticsHeatmapPreview")) $("analyticsHeatmapPreview").src = heatmapSrc;
    if ($("analyticsHeatmapFull")) $("analyticsHeatmapFull").src = heatmapSrc;
    $("downloadHeatmapBtn").href = analytics.heatmap_download_url;
    if ($("analyticsHeatmapDlMirror")) $("analyticsHeatmapDlMirror").href = analytics.heatmap_download_url;

    if ($("navResultsBtn")) $("navResultsBtn").disabled = false;

    syncDashboardFromData(data, analytics);
    renderCharts(analytics);
    if ($("plateSearchInput")) $("plateSearchInput").value = "";
    renderVehiclesPlatesTable("");
    if ($("plateDetectionSearchInput")) $("plateDetectionSearchInput").value = "";
    renderPlateDetectionTable("");
    await fetchAndRenderRecovery(jobId);
    $("trackingSearchInput").value = "";
    renderTrackingTable("");

    try {
      state.snapshotImage = await loadSnapshotImage(analytics.snapshot_url);
      populateTrackSelector(analytics.objects || []);
      if (analytics.line_crossings && analytics.line_crossings.line) {
        const ln = analytics.line_crossings.line;
        state.linePoints = [{ x: ln.x1, y: ln.y1 }, { x: ln.x2, y: ln.y2 }];
        renderEntryExitStats(analytics.line_crossings);
        $("lineInstruction").textContent =
          `Line active: (${Math.round(ln.x1)}, ${Math.round(ln.y1)}) → (${Math.round(ln.x2)}, ${Math.round(ln.y2)}). Click Redraw Line to place a new line.`;
      } else {
        state.linePoints = [];
        renderEntryExitStats(null);
        $("lineInstruction").textContent =
          "Click two points on the frame below to draw a counting line and compute IN / OUT crossings.";
      }
      drawEntryExitCanvas();

      const framesPromise = fetch(`/api/analysis/${encodeURIComponent(jobId)}/frames`).then(async (framesRes) => {
        if (framesRes.ok && window.VisionSeek) {
          const framesPayload = await window.safeParseJson(framesRes, "Failed to load frames");
          window.VisionSeek.setFrameData(
            framesPayload.frames || [],
            framesPayload.video_info || info,
            state.analyticsData ? (state.analyticsData.objects || []) : []
          );
        }
      });
      const zonesPromise = window.VisionZones
        ? window.VisionZones.loadForJob(jobId, state.snapshotImage, {
            onZonesChanged(zones) {
              if (window.VisionSeek) window.VisionSeek.setZones(zones);
            },
            onZoneEvents(zoneEvents) {
              state.zoneEvents = zoneEvents || [];
              syncTimelineEvents();
            },
            onError(msg) {
              showError(msg);
            },
            onSeekEvent(frameIndex, trackId) {
              if (window.VisionSeek) {
                showView("results");
                window.VisionSeek.seekToFrame(frameIndex, trackId, true);
              }
            },
          })
        : Promise.resolve();
      await Promise.all([framesPromise, zonesPromise]);
      await fetchAndRenderPrediction();
    } catch (imgErr) {
      showError(imgErr.message || "Unable to load frame snapshot for overlays.");
    }
  }

  async function loadAndShowResults(jobId, targetView = "results") {
    clearError();
    try {
      await populateJobWorkspace(jobId);
      await showView(targetView);
    } catch (err) {
      showError(err.message || "Failed to load analysis results.");
    }
  }

  // History & Dashboard Recent Activity
  function renderDashboardRecent(items) {
    const tbody = $("dashRecentBody");
    if (!tbody) return;
    const recent = (items || []).slice(0, 4);
    tbody.innerHTML = "";
    if (!recent.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No recent jobs yet. Upload a video to start tracking.</td></tr>`;
      return;
    }
    recent.forEach((item) => {
      const tr = document.createElement("tr");
      const status = item.status || "unknown";
      const badgeClass = `badge-${status}`;
      const actionBtn =
        status === "completed"
          ? `<button class="btn btn-secondary btn-sm dash-view-job-btn" data-job="${item.job_id}" type="button">View</button>`
          : `<span class="muted-inline">${Math.round(item.progress || 0)}%</span>`;
      tr.innerHTML = `
        <td><strong>${escapeHtml(item.filename || item.job_id)}</strong></td>
        <td><span class="badge ${badgeClass}">${escapeHtml(status)}</span></td>
        <td>${formatDuration(item.duration_seconds)}</td>
        <td>${formatDateShort(item.created_at)}</td>
        <td style="text-align:end">${actionBtn}</td>
      `;
      tbody.appendChild(tr);
    });
    tbody.querySelectorAll(".dash-view-job-btn").forEach((btn) => {
      btn.addEventListener("click", () => loadAndShowResults(btn.dataset.job, "results"));
    });
  }

  function renderHistoryTable() {
    const tbody = $("historyTableBody");
    if (!tbody) return;

    const searchQ = (($("historySearchInput") && $("historySearchInput").value) || "").trim().toLowerCase();
    const statusFilter = (($("historyStatusFilter") && $("historyStatusFilter").value) || "").trim().toLowerCase();

    const filtered = (state.historyItems || []).filter((item) => {
      const matchesName = !searchQ || (item.filename || item.job_id || "").toLowerCase().includes(searchQ);
      const matchesStatus = !statusFilter || (item.status || "").toLowerCase() === statusFilter;
      return matchesName && matchesStatus;
    });

    const total = filtered.length;
    const totalPages = Math.max(1, Math.ceil(total / HISTORY_PAGE_SIZE));
    state.historyPage = Math.max(1, Math.min(state.historyPage, totalPages));
    const startIdx = (state.historyPage - 1) * HISTORY_PAGE_SIZE;
    const pageItems = filtered.slice(startIdx, startIdx + HISTORY_PAGE_SIZE);

    if ($("historyCountSummary")) {
      $("historyCountSummary").textContent = total
        ? `Showing ${startIdx + 1}–${Math.min(startIdx + pageItems.length, total)} of ${total} results`
        : "Showing 0 results";
    }

    const pager = $("historyPaginationControls");
    if (pager) {
      pager.innerHTML = "";
      for (let p = 1; p <= totalPages; p += 1) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = `page-btn${p === state.historyPage ? " active" : ""}`;
        b.textContent = String(p);
        b.addEventListener("click", () => {
          state.historyPage = p;
          renderHistoryTable();
        });
        pager.appendChild(b);
      }
    }

    tbody.innerHTML = "";
    if (pageItems.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No matching jobs found.</td></tr>`;
      return;
    }

    pageItems.forEach((item, idx) => {
      const tr = document.createElement("tr");
      const status = item.status || "unknown";
      const badgeClass = `badge-${status}`;
      const createdText = formatDateShort(item.created_at);

      let primaryBtn = "";
      if (status === "completed") {
        primaryBtn = `<button class="btn btn-secondary btn-sm history-view-btn" data-job="${item.job_id}" type="button">View Results</button>`;
      } else if (status === "processing" || status === "queued") {
        primaryBtn = `<button class="btn btn-secondary btn-sm history-track-btn" data-job="${item.job_id}" type="button">Track (${Math.round(item.progress || 0)}%)</button>`;
      }
      const deleteBtn = `<button class="btn btn-danger-soft btn-sm history-delete-btn" data-job="${item.job_id}" type="button">Delete</button>`;

      tr.innerHTML = `
        <td>${startIdx + idx + 1}</td>
        <td><strong>${escapeHtml(item.filename || item.job_id)}</strong></td>
        <td><span class="badge ${badgeClass}">${escapeHtml(status)}</span></td>
        <td>${formatDuration(item.duration_seconds)}</td>
        <td>${createdText}</td>
        <td><div class="results-actions">${primaryBtn}${deleteBtn}</div></td>
      `;
      tbody.appendChild(tr);
    });

    tbody.querySelectorAll(".history-view-btn").forEach((btn) => {
      btn.addEventListener("click", () => loadAndShowResults(btn.dataset.job));
    });
    tbody.querySelectorAll(".history-track-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.currentJobId = btn.dataset.job;
        showView("upload");
        $("metadataPanel").classList.add("hidden");
        $("progressPanel").classList.remove("hidden");
        beginPolling(btn.dataset.job);
      });
    });
    tbody.querySelectorAll(".history-delete-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const jobId = btn.dataset.job;
        if (!window.confirm("Delete this video analysis from PostgreSQL and free disk space?")) {
          return;
        }
        btn.disabled = true;
        btn.textContent = "Deleting...";
        try {
          const delRes = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
          const delData = await window.safeParseJson(delRes, "Failed to delete job");
          if (!delRes.ok) {
            throw new Error(delData.detail || "Failed to delete job.");
          }
          if (state.currentJobId === jobId) {
            state.currentJobId = null;
            state.analyticsData = null;
          }
          await loadHistory();
        } catch (delErr) {
          btn.disabled = false;
          btn.textContent = "Delete";
          showError(delErr.message || "Failed to delete analysis.");
        }
      });
    });
  }

  async function loadHistory() {
    const spinner = $("historySpinner");
    if (spinner) spinner.classList.remove("hidden");

    try {
      const res = await fetch("/api/history");
      const data = await window.safeParseJson(res, "Failed to load job history");
      updateDbBanner(Boolean(data.db_connected), data.db_error);

      state.historyItems = data.items || [];
      renderDashboardRecent(state.historyItems);
      renderHistoryTable();

      if (!state.currentJobId) {
        const latestCompleted = state.historyItems.find((item) => item.status === "completed");
        if (latestCompleted) {
          populateJobWorkspace(latestCompleted.job_id).catch(() => {});
        }
      }
    } catch (err) {
      showError(err.message || "Failed to load job history.");
    } finally {
      if (spinner) spinner.classList.add("hidden");
    }
  }

  // Wire event listeners
  function initEvents() {
    $("closeErrorBtn").addEventListener("click", clearError);

    if ($("sidebarOpenBtn")) $("sidebarOpenBtn").addEventListener("click", () => setSidebarOpen(true));
    if ($("sidebarCloseBtn")) $("sidebarCloseBtn").addEventListener("click", () => setSidebarOpen(false));
    if ($("sidebarBackdrop")) $("sidebarBackdrop").addEventListener("click", () => setSidebarOpen(false));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") setSidebarOpen(false);
    });

    document.querySelectorAll(".sidebar-nav .nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => showView(btn.dataset.view));
    });
    $("navHomeBrand").addEventListener("click", (e) => {
      e.preventDefault();
      showView("home");
    });
    $("heroUploadBtn").addEventListener("click", () => showView("upload"));
    $("heroHistoryBtn").addEventListener("click", () => showView("history"));
    if ($("dashEmptyUploadBtn")) $("dashEmptyUploadBtn").addEventListener("click", () => showView("upload"));
    if ($("dashViewAllBtn")) $("dashViewAllBtn").addEventListener("click", () => showView("history"));
    if ($("logoutResetBtn")) {
      $("logoutResetBtn").addEventListener("click", async () => {
        await fetch("/auth/logout", { method: "POST" });
        location.href = "/login";
      });
    }

    $("resultsNewUploadBtn").addEventListener("click", () => {
      resetUploadUI();
      showView("upload");
    });
    $("resetUploadBtn").addEventListener("click", resetUploadUI);
    $("startAnalysisBtn").addEventListener("click", startAnalysis);
    if ($("cancelUploadBtn")) $("cancelUploadBtn").addEventListener("click", cancelUpload);
    if ($("cancelProcessingBtn")) $("cancelProcessingBtn").addEventListener("click", cancelProcessing);
    $("refreshHistoryBtn").addEventListener("click", loadHistory);
    if ($("settingsCheckHealthBtn")) $("settingsCheckHealthBtn").addEventListener("click", checkHealth);

    // Slider <-> hidden select sync
    if ($("confRangeInput")) {
      $("confRangeInput").addEventListener("input", (e) => {
        const val = Number(e.target.value || 0.25).toFixed(2);
        if ($("confSliderReadout")) $("confSliderReadout").textContent = val;
        if ($("confSelect")) $("confSelect").value = val;
      });
    }

    // Quick Examples
    document.querySelectorAll(".example-thumb-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const sampleUrl = btn.dataset.sample;
        const filename = btn.dataset.filename || "sample-video.mp4";
        try {
          const res = await fetch(sampleUrl);
          if (!res.ok) throw new Error("Sample video is unavailable.");
          const blob = await res.blob();
          const file = new File([blob], filename, { type: "video/mp4" });
          await handleFileSelected(file);
        } catch (err) {
          showError(err.message || "Unable to load quick example.");
        }
      });
    });

    // Global search
    if ($("globalSearchInput")) {
      $("globalSearchInput").addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          const q = e.target.value || "";
          if ($("historySearchInput")) $("historySearchInput").value = q;
          if ($("trackingSearchInput")) $("trackingSearchInput").value = q;
          state.historyPage = 1;
          renderHistoryTable();
          renderTrackingTable(q);
          showView("history");
        }
      });
    }

    // History filter & search
    if ($("historySearchInput")) {
      $("historySearchInput").addEventListener("input", () => {
        state.historyPage = 1;
        renderHistoryTable();
      });
    }
    if ($("historyStatusFilter")) {
      $("historyStatusFilter").addEventListener("change", () => {
        state.historyPage = 1;
        renderHistoryTable();
      });
    }

    // Tabs
    initTablist("resultsTablist", (tab) => {
      if (tab.id === "resTabTrajectory") fetchAndRenderPrediction();
    });
    initTablist("analyticsTablist");

    if ($("jumpToTrackingTablesBtn")) {
      $("jumpToTrackingTablesBtn").addEventListener("click", () => showView("tracking"));
    }
    if ($("expandHeatmapBtn")) {
      $("expandHeatmapBtn").addEventListener("click", () => {
        const tab = $("anTabDensity");
        if (tab) tab.click();
      });
    }

    // Zone quick filter preset
    if ($("zoneFilterPreset")) {
      $("zoneFilterPreset").addEventListener("change", (e) => {
        const preset = e.target.value;
        const boxes = document.querySelectorAll("#zoneClassFilterGroup input[type=checkbox]");
        if (preset === "vehicles") {
          boxes.forEach((b) => {
            b.checked = ["car", "bicycle", "motorcycle", "bus", "truck"].includes(b.value);
          });
        } else if (preset === "humans") {
          boxes.forEach((b) => {
            b.checked = b.value === "person";
          });
        } else if (preset === "all") {
          boxes.forEach((b) => {
            b.checked = false;
          });
        }
      });
    }

    $("trackSelect").addEventListener("change", (e) => {
      drawTrackSnapshot(e.target.value);
      if ($("predictionTrackSelect")) $("predictionTrackSelect").value = e.target.value;
      if (window.VisionSeek) window.VisionSeek.highlightTrack(e.target.value);
      fetchAndRenderPrediction();
    });

    if ($("jumpFirstAppearanceBtn")) {
      $("jumpFirstAppearanceBtn").addEventListener("click", () => {
        const tid = $("trackSelect").value;
        const objs = (state.analyticsData && state.analyticsData.objects) || [];
        const obj = objs.find((o) => String(o.track_id) === String(tid));
        if (obj && window.VisionSeek) {
          showView("results");
          window.VisionSeek.seekToFrame(obj.first_frame, obj.track_id, true);
        }
      });
    }

    $("trackSnapshotCanvas").addEventListener("click", (e) => {
      const canvas = $("trackSnapshotCanvas");
      const tid = $("trackSelect").value;
      const objs = (state.analyticsData && state.analyticsData.objects) || [];
      const obj = objs.find((o) => String(o.track_id) === String(tid));
      if (!obj || !obj.trajectory || obj.trajectory.length === 0 || !canvas.width) return;

      const rect = canvas.getBoundingClientRect();
      const cx = ((e.clientX - rect.left) / rect.width) * canvas.width;
      const cy = ((e.clientY - rect.top) / rect.height) * canvas.height;
      let bestIdx = 0;
      let bestDist = Infinity;
      obj.trajectory.forEach((pt, idx) => {
        const d = Math.hypot(pt[0] - cx, pt[1] - cy);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = idx;
        }
      });
      if (bestDist <= 30 && window.VisionSeek) {
        const skip = Number((state.analyticsData.video_info && state.analyticsData.video_info.frame_skip) || 1);
        const targetFrame = Number(obj.first_frame || 0) + bestIdx * skip;
        showView("results");
        window.VisionSeek.seekToFrame(targetFrame, obj.track_id, true);
      }
    });

    if ($("predictionTrackSelect")) {
      $("predictionTrackSelect").addEventListener("change", (e) => {
        $("trackSelect").value = e.target.value;
        drawTrackSnapshot(e.target.value);
        if (window.VisionSeek) window.VisionSeek.highlightTrack(e.target.value);
        fetchAndRenderPrediction();
      });
    }
    if ($("predictionHorizonSlider")) {
      $("predictionHorizonSlider").addEventListener("input", () => {
        const val = Number($("predictionHorizonSlider").value || 2.0);
        if ($("predictionHorizonVal")) $("predictionHorizonVal").textContent = `${val.toFixed(1)}s`;
        schedulePredictionUpdate(120);
      });
    }
    if ($("predictionToggle")) {
      $("predictionToggle").addEventListener("change", fetchAndRenderPrediction);
    }
    if ($("refreshPredictionBtn")) {
      $("refreshPredictionBtn").addEventListener("click", fetchAndRenderPrediction);
    }

    if (window.VisionSeek) {
      window.VisionSeek.init({
        videoEl: $("resultVideoPlayer"),
        overlayCanvas: $("videoOverlayCanvas"),
        videoWrapper: $("videoWrapper"),
        timelineTrack: $("eventTimelineTrack"),
        timelinePlayhead: $("eventTimelinePlayhead"),
        timelineTooltip: $("eventTimelineTooltip"),
        onTimeChange() {
          if ($("predictionToggle") && $("predictionToggle").checked) {
            schedulePredictionUpdate(180);
          }
        },
        onTrackSelect(tid) {
          $("trackSelect").value = String(tid);
          if ($("predictionTrackSelect")) $("predictionTrackSelect").value = String(tid);
          drawTrackSnapshot(tid);
          fetchAndRenderPrediction();
        },
      });
    }

    if ($("plateSearchInput")) {
      $("plateSearchInput").addEventListener("input", (e) => {
        renderVehiclesPlatesTable(e.target.value);
      });
    }

    if ($("plateDetectionSearchInput")) {
      $("plateDetectionSearchInput").addEventListener("input", (e) => {
        renderPlateDetectionTable(e.target.value);
      });
    }

    $("trackingSearchInput").addEventListener("input", (e) => {
      renderTrackingTable(e.target.value);
    });

    $("entryExitCanvas").addEventListener("click", async (e) => {
      const canvas = $("entryExitCanvas");
      if (!state.snapshotImage || !canvas.width || !canvas.height) return;

      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      const x = (e.clientX - rect.left) * scaleX;
      const y = (e.clientY - rect.top) * scaleY;

      if (state.linePoints.length >= 2) {
        state.linePoints = [{ x, y }];
        $("lineInstruction").textContent = "Point 1 placed. Click a second point to complete the counting line.";
        drawEntryExitCanvas();
        return;
      }

      state.linePoints.push({ x, y });
      drawEntryExitCanvas();
      if (state.linePoints.length === 1) {
        $("lineInstruction").textContent = "Point 1 placed. Click a second point to complete the counting line.";
      } else if (state.linePoints.length === 2) {
        await computeEntryExitForLine();
      }
    });

    $("redrawLineBtn").addEventListener("click", () => {
      state.linePoints = [];
      drawEntryExitCanvas();
      $("lineInstruction").textContent = "Click two points on the frame to draw a new counting line.";
    });

    $("clearLineBtn").addEventListener("click", async () => {
      state.linePoints = [];
      drawEntryExitCanvas();
      renderEntryExitStats(null);
      $("lineInstruction").textContent = "Click two points on the frame below to draw a counting line and compute IN / OUT crossings.";
      if (state.currentJobId) {
        await fetch(`/api/analytics/${encodeURIComponent(state.currentJobId)}/entry-exit`, {
          method: "DELETE",
        }).catch(() => {});
      }
    });

    const dropzone = $("dropzone");
    const fileInput = $("fileInput");

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        handleFileSelected(fileInput.files[0]);
      }
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("dragover");
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files[0]) {
        handleFileSelected(files[0]);
      }
    });
  }

  initTheme();
  initEvents();
  checkHealth();
  loadHistory();
})();

fetch("/auth/me").then(r => r.ok ? r.json() : null).then(me => {
  if (!me || !me.name) return;
  const roleEl = document.querySelector(".sidebar-user-role");
  if (roleEl) roleEl.style.display = "none";
  const topbarAvatar = document.querySelector(".topbar-avatar");
  if (topbarAvatar) topbarAvatar.style.setProperty("display", "none", "important");
  const sidebarAvatar = document.querySelector(".sidebar-user .avatar-circle");
  if (sidebarAvatar) sidebarAvatar.textContent = me.name[0];
  const sidebarName = document.querySelector(".sidebar-user-name");
  if (sidebarName) sidebarName.textContent = me.name;
  const welcomeHeading = document.querySelector(".welcome-copy h1");
  if (welcomeHeading && welcomeHeading.firstChild && welcomeHeading.firstChild.nodeType === Node.TEXT_NODE) {
    welcomeHeading.firstChild.nodeValue = `Welcome, ${me.name}! `;
  }
});
