(() => {
  window.safeParseJson = async function safeParseJson(res, fallbackMsg = "Request failed") {
    const raw = await res.text();
    if (!raw || !raw.trim()) {
      if (!res.ok) {
        throw new Error(
          `${fallbackMsg} (HTTP ${res.status} empty response — server may have restarted or exceeded memory limits).`
        );
      }
      return {};
    }
    try {
      return JSON.parse(raw);
    } catch {
      throw new Error(`${fallbackMsg} (HTTP ${res.status}: unexpected non-JSON server response).`);
    }
  };

  const seekState = {
    videoEl: null,
    overlayCanvas: null,
    videoWrapper: null,
    timelineTrack: null,
    timelinePlayhead: null,
    timelineTooltip: null,
    frames: [],
    videoInfo: {},
    zones: [],
    events: [],
    prediction: null,
    predictionEnabled: true,
    highlightedTrackId: null,
    objects: [],
    onTimeChangeCallback: null,
    onTrackSelectCallback: null,
  };

  function getFps() {
    const fps = Number(seekState.videoInfo && seekState.videoInfo.fps);
    return fps > 0 ? fps : 30;
  }

  function getDuration() {
    const v = seekState.videoEl;
    if (v && Number.isFinite(v.duration) && v.duration > 0) return v.duration;
    const d = Number(seekState.videoInfo && seekState.videoInfo.duration_seconds);
    return d > 0 ? d : 1;
  }

  function computeDisplayedVideoRect() {
    const video = seekState.videoEl;
    const canvas = seekState.overlayCanvas;
    if (!video || !canvas) return null;

    const rect = video.getBoundingClientRect();
    const cssW = rect.width;
    const cssH = rect.height;
    if (cssW <= 0 || cssH <= 0) return null;

    // Match canvas backing resolution to CSS size for crisp rendering
    if (canvas.width !== Math.round(cssW) || canvas.height !== Math.round(cssH)) {
      canvas.width = Math.round(cssW);
      canvas.height = Math.round(cssH);
    }

    const vidW = video.videoWidth || Number(seekState.videoInfo.width) || cssW;
    const vidH = video.videoHeight || Number(seekState.videoInfo.height) || cssH;
    const vidAspect = vidW / vidH;
    const boxAspect = cssW / cssH;

    let drawW = cssW;
    let drawH = cssH;
    let offsetX = 0;
    let offsetY = 0;

    if (boxAspect > vidAspect) {
      drawH = cssH;
      drawW = cssH * vidAspect;
      offsetX = (cssW - drawW) / 2;
    } else {
      drawW = cssW;
      drawH = cssW / vidAspect;
      offsetY = (cssH - drawH) / 2;
    }

    return { offsetX, offsetY, drawW, drawH, vidW, vidH };
  }

  function findClosestFrame(timeSec) {
    const frames = seekState.frames;
    if (!frames || frames.length === 0) return null;

    let lo = 0;
    let hi = frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (Number(frames[mid].timestamp_sec || 0) < timeSec) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (lo > 0) {
      const dPrev = Math.abs(Number(frames[lo - 1].timestamp_sec || 0) - timeSec);
      const dCurr = Math.abs(Number(frames[lo].timestamp_sec || 0) - timeSec);
      if (dPrev < dCurr) return frames[lo - 1];
    }
    return frames[lo];
  }

  function renderOverlay() {
    const canvas = seekState.overlayCanvas;
    const video = seekState.videoEl;
    if (!canvas || !video) return;

    const layout = computeDisplayedVideoRect();
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!layout) return;

    const { offsetX, offsetY, drawW, drawH } = layout;
    ctx.save();
    ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
    ctx.fillRect(0, 0, canvas.width, 42);
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc(16, 21, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 13px sans-serif";
    ctx.fillText("Recognition complete", 28, 26);
    const timeLabel = new Date(Number(video.currentTime || 0) * 1000)
      .toISOString()
      .slice(11, 19);
    ctx.textAlign = "right";
    ctx.fillText(timeLabel, canvas.width - 12, 26);
    ctx.textAlign = "left";
    ctx.restore();
    const procW = Number(seekState.videoInfo.width) || layout.vidW;
    const procH = Number(seekState.videoInfo.height) || layout.vidH;
    const origW = Number(seekState.videoInfo.original_width) || procW;
    const origH = Number(seekState.videoInfo.original_height) || procH;

    const toCanvasProc = (px, py) => [
      offsetX + (px / procW) * drawW,
      offsetY + (py / procH) * drawH,
    ];
    const toCanvasOrig = (ox, oy) => [
      offsetX + (ox / origW) * drawW,
      offsetY + (oy / origH) * drawH,
    ];

    // 1. Draw saved zones aligned to current video dimensions
    (seekState.zones || []).forEach((z) => {
      const pts = (z.points || []).map((pt) => toCanvasOrig(pt[0], pt[1]));
      if (pts.length < 2) return;
      ctx.save();
      ctx.strokeStyle = z.color || "#22c55e";
      ctx.fillStyle = z.color || "#22c55e";
      ctx.lineWidth = 2;

      if (z.type === "line" && pts.length === 2) {
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        ctx.lineTo(pts[1][0], pts[1][1]);
        ctx.stroke();
      } else if (pts.length >= 3) {
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i += 1) ctx.lineTo(pts[i][0], pts[i][1]);
        ctx.closePath();
        ctx.globalAlpha = 0.16;
        ctx.fill();
        ctx.globalAlpha = 0.9;
        ctx.stroke();
      }

      ctx.globalAlpha = 1;
      ctx.font = "bold 12px sans-serif";
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = 3;
      ctx.strokeText(z.name || "Zone", pts[0][0] + 4, Math.max(14, pts[0][1] - 4));
      ctx.fillStyle = "#ffffff";
      ctx.fillText(z.name || "Zone", pts[0][0] + 4, Math.max(14, pts[0][1] - 4));
      ctx.restore();
    });

    // 2. Highlight active/selected object on current frame
    const currTime = Number(video.currentTime || 0);
    const frameObj = findClosestFrame(currTime);
    if (frameObj && Array.isArray(frameObj.objects)) {
      frameObj.objects.forEach((item) => {
        const isHighlighted =
          seekState.highlightedTrackId !== null &&
          String(item.track_id) === String(seekState.highlightedTrackId);
        if (!isHighlighted) return;

        const [x1, y1, x2, y2] = item.bbox || [0, 0, 0, 0];
        const [cx1, cy1] = toCanvasProc(x1, y1);
        const [cx2, cy2] = toCanvasProc(x2, y2);
        const [ccx, ccy] = toCanvasProc(item.centroid[0], item.centroid[1]);

        ctx.save();
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 3;
        ctx.strokeRect(cx1 - 3, cy1 - 3, cx2 - cx1 + 6, cy2 - cy1 + 6);
        ctx.fillStyle = "#facc15";
        ctx.beginPath();
        ctx.arc(ccx, ccy, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      });
    }

    // 2b. Recognition-style labels for vehicles (type, plate, estimated speed)
    const vehicleClasses = new Set(["car", "motorcycle", "bus", "truck"]);
    const objectById = new Map(
      (seekState.objects || []).map((obj) => [String(obj.track_id), obj])
    );
    if (frameObj && Array.isArray(frameObj.objects)) {
      frameObj.objects.forEach((item) => {
        if (!vehicleClasses.has(item.class_name)) return;
        const [x1, y1, x2, y2] = item.bbox || [0, 0, 0, 0];
        const [cx1, cy1] = toCanvasProc(x1, y1);
        const [cx2, cy2] = toCanvasProc(x2, y2);
        const obj = objectById.get(String(item.track_id)) || {};
        const plateText = obj.plate_text || item.plate_text || "Detecting";
        const speed = Number(obj.estimated_speed_kmh || 0);
        const lines = [
          `Type: ${String(item.class_name).charAt(0).toUpperCase()}${String(item.class_name).slice(1)}`,
          `Number Plate: ${plateText}`,
          `Speed: ${speed.toFixed(0)} km/h`,
        ];

        ctx.save();
        ctx.strokeStyle = "#ef4444";
        ctx.lineWidth = 2;
        ctx.strokeRect(cx1, cy1, cx2 - cx1, cy2 - cy1);

        ctx.font = "bold 12px sans-serif";
        const widths = lines.map((line) => ctx.measureText(line).width);
        const panelWidth = Math.ceil(Math.max(...widths) + 12);
        const panelHeight = lines.length * 18 + 8;
        let panelX = cx1;
        let panelY = cy2 + 4;
        if (panelX + panelWidth > canvas.width) panelX = canvas.width - panelWidth - 4;
        if (panelY + panelHeight > canvas.height) panelY = Math.max(4, cy1 - panelHeight - 4);

        ctx.fillStyle = "rgba(37, 99, 235, 0.92)";
        ctx.fillRect(panelX, panelY, panelWidth, panelHeight);
        ctx.strokeStyle = "#ef4444";
        ctx.strokeRect(panelX, panelY, panelWidth, panelHeight);
        ctx.fillStyle = "#ffffff";
        lines.forEach((line, index) => {
          ctx.fillText(line, panelX + 6, panelY + 17 + index * 18);
        });
        ctx.restore();
      });
    }

    // 3. Draw trajectory prediction overlay (past solid, predicted dashed, uncertainty circles)
    const pred = seekState.prediction;
    if (seekState.predictionEnabled && pred && pred.has_prediction) {
      const past = pred.past_points || [];
      const future = pred.predicted_points || [];
      ctx.save();

      if (past.length >= 2) {
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        const [sx, sy] = toCanvasProc(past[0].x, past[0].y);
        ctx.moveTo(sx, sy);
        for (let i = 1; i < past.length; i += 1) {
          const [px, py] = toCanvasProc(past[i].x, past[i].y);
          ctx.lineTo(px, py);
        }
        ctx.stroke();
      }

      if (future.length >= 1) {
        const scaleR = drawW / procW;
        // Semi-transparent uncertainty circles
        future.forEach((pt, idx) => {
          if (idx % 2 !== 0 && idx !== future.length - 1) return;
          const [fx, fy] = toCanvasProc(pt.x, pt.y);
          ctx.fillStyle = "rgba(245, 158, 11, 0.16)";
          ctx.strokeStyle = "rgba(245, 158, 11, 0.45)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(fx, fy, Math.max(4, pt.uncertainty_radius_px * scaleR), 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        });

        // Dashed predicted trajectory line
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2.8;
        ctx.setLineDash([7, 5]);
        ctx.beginPath();
        if (past.length > 0) {
          const lastPast = past[past.length - 1];
          const [ax, ay] = toCanvasProc(lastPast.x, lastPast.y);
          ctx.moveTo(ax, ay);
        } else {
          const [fx0, fy0] = toCanvasProc(future[0].x, future[0].y);
          ctx.moveTo(fx0, fy0);
        }
        future.forEach((pt) => {
          const [fx, fy] = toCanvasProc(pt.x, pt.y);
          ctx.lineTo(fx, fy);
        });
        ctx.stroke();
        ctx.setLineDash([]);

        const endPt = future[future.length - 1];
        const [ex, ey] = toCanvasProc(endPt.x, endPt.y);
        ctx.fillStyle = "#f59e0b";
        ctx.beginPath();
        ctx.arc(ex, ey, 5, 0, Math.PI * 2);
        ctx.fill();

        const label = `#${pred.track_id} Predicted (estimate)`;
        ctx.font = "bold 12px sans-serif";
        ctx.strokeStyle = "#000000";
        ctx.lineWidth = 3;
        const lx = Math.max(6, Math.min(canvas.width - 175, ex + 8));
        const ly = Math.max(18, ey - 8);
        ctx.strokeText(label, lx, ly);
        ctx.fillStyle = "#fde68a";
        ctx.fillText(label, lx, ly);
      }
      ctx.restore();
    }

    updateTimelinePlayhead();
  }

  function updateTimelinePlayhead() {
    if (!seekState.timelinePlayhead || !seekState.videoEl) return;
    const dur = getDuration();
    const pct = Math.max(0, Math.min(100, (Number(seekState.videoEl.currentTime || 0) / dur) * 100));
    seekState.timelinePlayhead.style.left = `${pct}%`;
    if (seekState.timelineTrack) seekState.timelineTrack.style.background = `linear-gradient(90deg, var(--primary) ${pct}%, var(--bg-muted) ${pct}%)`;
  }

  function renderTimelineMarkers() {
    const track = seekState.timelineTrack;
    const tooltip = seekState.timelineTooltip;
    if (!track) return;

    track.querySelectorAll(".timeline-marker").forEach((el) => el.remove());
    const dur = getDuration();

    (seekState.events || []).forEach((ev) => {
      const tSec =
        ev.timestamp_sec !== undefined
          ? Number(ev.timestamp_sec)
          : Number(ev.frame_index || 0) / getFps();
      const pct = Math.max(0, Math.min(100, (tSec / dur) * 100));

      const marker = document.createElement("button");
      marker.type = "button";
      marker.className = "timeline-marker";
      const evtName = String(ev.event || ev.direction || "").toLowerCase();
      if (evtName === "entered" || evtName === "in") {
        marker.style.backgroundColor = "#22c55e";
      } else if (evtName === "exited" || evtName === "out") {
        marker.style.backgroundColor = "#ef4444";
      } else {
        marker.style.backgroundColor = ev.zone_color || "#38bdf8";
      }
      marker.style.left = `${pct}%`;
      marker.setAttribute(
        "aria-label",
        `Track #${ev.track_id} ${ev.class_name} ${ev.event || ""} at ${tSec.toFixed(2)}s`
      );

      marker.addEventListener("mouseenter", () => {
        if (!tooltip) return;
        tooltip.textContent = `#${ev.track_id} ${ev.class_name} • ${ev.zone_name || "Line"} (${ev.event || ev.direction || "event"}) @ ${tSec.toFixed(2)}s`;
        tooltip.style.left = `${pct}%`;
        tooltip.classList.remove("hidden");
      });
      marker.addEventListener("mouseleave", () => {
        if (tooltip) tooltip.classList.add("hidden");
      });
      marker.addEventListener("click", (e) => {
        e.stopPropagation();
        seekToTime(tSec, ev.track_id, true);
      });

      track.appendChild(marker);
    });
  }

  function seekToTime(timeSec, trackId = null, pauseOnSeek = true) {
    const video = seekState.videoEl;
    if (!video) return;
    const dur = getDuration();
    const target = Math.max(0, Math.min(dur, Number(timeSec) || 0));

    if (trackId !== null && trackId !== undefined) {
      seekState.highlightedTrackId = trackId;
      if (seekState.onTrackSelectCallback) {
        seekState.onTrackSelectCallback(trackId);
      }
    }

    video.currentTime = target;
    if (pauseOnSeek) {
      video.pause();
    }
    renderOverlay();
    if (seekState.onTimeChangeCallback) {
      seekState.onTimeChangeCallback(target);
    }
  }

  function seekToFrame(frameIndex, trackId = null, pauseOnSeek = true) {
    const fps = getFps();
    const targetTime = Number(frameIndex || 0) / fps;
    seekToTime(targetTime, trackId, pauseOnSeek);
  }

  function init(options) {
    seekState.videoEl = options.videoEl;
    seekState.overlayCanvas = options.overlayCanvas;
    seekState.videoWrapper = options.videoWrapper;
    seekState.timelineTrack = options.timelineTrack;
    seekState.timelinePlayhead = options.timelinePlayhead;
    seekState.timelineTooltip = options.timelineTooltip;
    seekState.onTimeChangeCallback = options.onTimeChange || null;
    seekState.onTrackSelectCallback = options.onTrackSelect || null;

    const video = seekState.videoEl;
    if (!video) return;

    video.addEventListener("timeupdate", () => {
      renderOverlay();
      if (seekState.onTimeChangeCallback) {
        seekState.onTimeChangeCallback(Number(video.currentTime || 0));
      }
    });
    video.addEventListener("seeked", renderOverlay);
    video.addEventListener("loadedmetadata", () => {
      renderOverlay();
      renderTimelineMarkers();
    });

    if (typeof ResizeObserver !== "undefined" && seekState.videoWrapper) {
      const ro = new ResizeObserver(() => renderOverlay());
      ro.observe(seekState.videoWrapper);
    }
    window.addEventListener("resize", renderOverlay);
    document.addEventListener("fullscreenchange", () => {
      setTimeout(renderOverlay, 50);
    });

    if (seekState.timelineTrack) {
      seekState.timelineTrack.addEventListener("click", (e) => {
        const rect = seekState.timelineTrack.getBoundingClientRect();
        if (rect.width <= 0) return;
        const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        seekToTime(frac * getDuration(), null, false);
      });
    }

    // Keyboard shortcuts: Left/Right = 1s, Comma/Period = 1 frame
    document.addEventListener("keydown", (e) => {
      const resultsView = document.getElementById("view-results");
      if (!resultsView || resultsView.classList.contains("hidden")) return;
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;

      const fps = getFps();
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        seekToTime(Number(video.currentTime || 0) - 1.0, null, false);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        seekToTime(Number(video.currentTime || 0) + 1.0, null, false);
      } else if (e.key === ",") {
        e.preventDefault();
        seekToTime(Number(video.currentTime || 0) - 1.0 / fps, null, true);
      } else if (e.key === ".") {
        e.preventDefault();
        seekToTime(Number(video.currentTime || 0) + 1.0 / fps, null, true);
      }
    });
  }

  window.VisionSeek = {
    init,
    seekToTime,
    seekToFrame,
    renderOverlay,
    setFrameData(frames, videoInfo, objects) {
      seekState.frames = frames || [];
      seekState.videoInfo = videoInfo || {};
      seekState.objects = objects || [];
      renderTimelineMarkers();
      renderOverlay();
    },
    setZones(zones) {
      seekState.zones = zones || [];
      renderOverlay();
    },
    setEvents(events) {
      seekState.events = events || [];
      renderTimelineMarkers();
    },
    setPrediction(prediction) {
      seekState.prediction = prediction || null;
      renderOverlay();
    },
    setPredictionEnabled(enabled) {
      seekState.predictionEnabled = Boolean(enabled);
      renderOverlay();
    },
    highlightTrack(trackId) {
      seekState.highlightedTrackId = trackId;
      renderOverlay();
    },
    getCurrentTime() {
      return seekState.videoEl ? Number(seekState.videoEl.currentTime || 0) : 0;
    },
  };
})();
