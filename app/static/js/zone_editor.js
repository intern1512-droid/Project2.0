(() => {
  const editorState = {
    jobId: null,
    snapshotImg: null,
    canvas: null,
    origWidth: 640,
    origHeight: 360,
    zones: [],
    selectedZoneId: null,
    tool: "polygon", // polygon | rectangle | line | select
    draftPoints: [],
    dragRectStart: null,
    dragVertexIdx: -1,
    isDraggingZone: false,
    dragLastOrig: null,
    undoStack: [],
    redoStack: [],
    occupancyChart: null,
    onZonesChangedCallback: null,
    onZoneEventsCallback: null,
    onErrorCallback: null,
    onSeekEventCallback: null,
  };

  const $ = (id) => document.getElementById(id);

  function notifyError(msg) {
    if (editorState.onErrorCallback) editorState.onErrorCallback(msg);
  }

  function cloneZones(list) {
    return JSON.parse(JSON.stringify(list || []));
  }

  function pushUndo() {
    editorState.undoStack.push(cloneZones(editorState.zones));
    if (editorState.undoStack.length > 30) editorState.undoStack.shift();
    editorState.redoStack = [];
    updateUndoRedoButtons();
  }

  function updateUndoRedoButtons() {
    const u = $("zoneUndoBtn");
    const r = $("zoneRedoBtn");
    if (u) u.disabled = editorState.undoStack.length === 0;
    if (r) r.disabled = editorState.redoStack.length === 0;
  }

  function snapOrig(x, y) {
    const sx = Math.max(0, Math.min(editorState.origWidth, x));
    const sy = Math.max(0, Math.min(editorState.origHeight, y));
    // Snap near edges within 6 px
    const snapX = sx < 6 ? 0 : Math.abs(editorState.origWidth - sx) < 6 ? editorState.origWidth : sx;
    const snapY = sy < 6 ? 0 : Math.abs(editorState.origHeight - sy) < 6 ? editorState.origHeight : sy;
    return [Math.round(snapX * 10) / 10, Math.round(snapY * 10) / 10];
  }

  function clientToOrig(clientX, clientY) {
    const canvas = editorState.canvas;
    const rect = canvas.getBoundingClientRect();
    const cx = ((clientX - rect.left) / rect.width) * canvas.width;
    const cy = ((clientY - rect.top) / rect.height) * canvas.height;
    const ox = (cx / canvas.width) * editorState.origWidth;
    const oy = (cy / canvas.height) * editorState.origHeight;
    return snapOrig(ox, oy);
  }

  function origToCanvas(ox, oy) {
    const canvas = editorState.canvas;
    return [
      (ox / editorState.origWidth) * canvas.width,
      (oy / editorState.origHeight) * canvas.height,
    ];
  }

  function getSelectedZone() {
    return editorState.zones.find((z) => z.zone_id === editorState.selectedZoneId) || null;
  }

  function getFormClassFilter() {
    const checks = document.querySelectorAll("#zoneClassFilterGroup input[type=checkbox]:checked");
    return Array.from(checks).map((c) => c.value);
  }

  function syncFormFromSelected() {
    const z = getSelectedZone();
    const updateBtn = $("zoneUpdatePropsBtn");
    const dupBtn = $("zoneDuplicateBtn");
    const delBtn = $("zoneDeleteBtn");
    if (updateBtn) updateBtn.disabled = !z;
    if (dupBtn) dupBtn.disabled = !z;
    if (delBtn) delBtn.disabled = !z;
    if (!z) return;

    $("zoneNameInput").value = z.name || "";
    $("zoneColorInput").value = z.color || "#22c55e";
    const allowed = new Set(z.class_filter || []);
    document.querySelectorAll("#zoneClassFilterGroup input[type=checkbox]").forEach((cb) => {
      cb.checked = allowed.has(cb.value);
    });
  }

  function pointInPoly(px, py, pts) {
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const xi = pts[i][0], yi = pts[i][1];
      const xj = pts[j][0], yj = pts[j][1];
      if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / ((yj - yi) || 1e-9) + xi) {
        inside = !inside;
      }
    }
    return inside;
  }

  function distToSegment(px, py, x1, y1, x2, y2) {
    const vx = x2 - x1, vy = y2 - y1;
    const l2 = vx * vx + vy * vy;
    if (l2 <= 1e-6) return Math.hypot(px - x1, py - y1);
    const t = Math.max(0, Math.min(1, ((px - x1) * vx + (py - y1) * vy) / l2));
    return Math.hypot(px - (x1 + t * vx), py - (y1 + t * vy));
  }

  function hitTestZone(ox, oy) {
    for (let i = editorState.zones.length - 1; i >= 0; i -= 1) {
      const z = editorState.zones[i];
      const pts = z.points || [];
      if (z.type === "line" && pts.length === 2) {
        if (distToSegment(ox, oy, pts[0][0], pts[0][1], pts[1][0], pts[1][1]) <= 14) {
          return z;
        }
      } else if (pts.length >= 3 && pointInPoly(ox, oy, pts)) {
        return z;
      }
    }
    return null;
  }

  function renderCanvas() {
    const canvas = editorState.canvas;
    const img = editorState.snapshotImg;
    if (!canvas || !img) return;

    canvas.width = img.naturalWidth || 640;
    canvas.height = img.naturalHeight || 360;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    // Draw saved zones
    editorState.zones.forEach((z) => {
      const isSelected = z.zone_id === editorState.selectedZoneId;
      const pts = (z.points || []).map((p) => origToCanvas(p[0], p[1]));
      if (pts.length < 2) return;

      ctx.save();
      ctx.strokeStyle = z.color || "#22c55e";
      ctx.fillStyle = z.color || "#22c55e";
      ctx.lineWidth = isSelected ? 3.5 : 2.2;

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
        ctx.globalAlpha = isSelected ? 0.30 : 0.18;
        ctx.fill();
        ctx.globalAlpha = 1.0;
        ctx.stroke();
      }

      // Label
      ctx.font = "bold 13px sans-serif";
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = 3;
      const tag = z.class_filter && z.class_filter.length ? `${z.name} [${z.class_filter.join(",")}]` : z.name;
      ctx.strokeText(tag, pts[0][0] + 6, Math.max(18, pts[0][1] - 6));
      ctx.fillStyle = "#ffffff";
      ctx.fillText(tag, pts[0][0] + 6, Math.max(18, pts[0][1] - 6));

      // Draw vertex handles + midpoint add-handles for selected zone
      if (isSelected) {
        pts.forEach(([vx, vy]) => {
          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = "#0f172a";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(vx, vy, 6, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        });

        if (z.type === "area" && pts.length >= 3) {
          for (let i = 0; i < pts.length; i += 1) {
            const pA = pts[i];
            const pB = pts[(i + 1) % pts.length];
            const mx = (pA[0] + pB[0]) / 2;
            const my = (pA[1] + pB[1]) / 2;
            ctx.fillStyle = "rgba(56, 189, 248, 0.85)";
            ctx.beginPath();
            ctx.arc(mx, my, 4, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
      ctx.restore();
    });

    // Draw in-progress draft polygon / rectangle / line
    if (editorState.draftPoints.length > 0) {
      const dPts = editorState.draftPoints.map((p) => origToCanvas(p[0], p[1]));
      ctx.save();
      ctx.strokeStyle = $("zoneColorInput").value || "#22c55e";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(dPts[0][0], dPts[0][1]);
      for (let i = 1; i < dPts.length; i += 1) ctx.lineTo(dPts[i][0], dPts[i][1]);
      if (editorState.tool === "rectangle" && dPts.length === 4) ctx.closePath();
      ctx.stroke();
      ctx.setLineDash([]);
      dPts.forEach(([x, y]) => {
        ctx.fillStyle = "#facc15";
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.restore();
    }
  }

  function renderZoneList() {
    const listEl = $("zoneSavedList");
    if (!listEl) return;
    listEl.innerHTML = "";
    if (editorState.zones.length === 0) {
      listEl.innerHTML = `<p class="muted-note">No zones created yet. Use Polygon, Rectangle, or Line tools above.</p>`;
      return;
    }

    editorState.zones.forEach((z) => {
      const row = document.createElement("div");
      row.className = `zone-pill-row ${z.zone_id === editorState.selectedZoneId ? "selected" : ""}`;
      const filterTxt = z.class_filter && z.class_filter.length ? z.class_filter.join(", ") : "all classes";
      row.innerHTML = `
        <span class="zone-swatch" style="background:${z.color}"></span>
        <div class="zone-pill-meta">
          <strong>${z.name}</strong>
          <small>${z.shape || z.type} &bull; ${filterTxt}</small>
        </div>
      `;
      row.addEventListener("click", () => {
        editorState.selectedZoneId = z.zone_id;
        syncFormFromSelected();
        renderZoneList();
        renderCanvas();
      });
      listEl.appendChild(row);
    });
  }

  async function persistZoneCreate(zoneObj) {
    const res = await fetch(`/api/analysis/${encodeURIComponent(editorState.jobId)}/zones`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(zoneObj),
    });
    const data = await window.safeParseJson(res, "Zone request failed");
    if (!res.ok) throw new Error(data.detail || "Failed to save zone.");
    return data.zone;
  }

  async function persistZoneUpdate(zoneObj) {
    const res = await fetch(
      `/api/analysis/${encodeURIComponent(editorState.jobId)}/zones/${encodeURIComponent(zoneObj.zone_id)}`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(zoneObj),
      }
    );
    const data = await window.safeParseJson(res, "Zone request failed");
    if (!res.ok) throw new Error(data.detail || "Failed to update zone.");
    return data.zone;
  }

  async function syncAllZonesToServer(zonesList) {
    const res = await fetch(`/api/analysis/${encodeURIComponent(editorState.jobId)}/zones/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ zones: zonesList }),
    });
    const data = await window.safeParseJson(res, "Zone request failed");
    if (!res.ok) throw new Error(data.detail || "Failed to sync zones.");
    editorState.zones = data.zones || [];
    if (editorState.onZonesChangedCallback) editorState.onZonesChangedCallback(editorState.zones);
  }

  async function finishDraftPolygonOrLine(typeOverride) {
    const pts = editorState.draftPoints;
    const zType = typeOverride || (editorState.tool === "line" ? "line" : "area");
    if (zType === "area" && pts.length < 3) {
      notifyError("Polygon zones require at least 3 points.");
      return;
    }
    if (zType === "line" && pts.length !== 2) {
      notifyError("Line zones require 2 points.");
      return;
    }

    const defaultName =
      ($("zoneNameInput").value || "").trim() ||
      `${zType === "line" ? "Line" : "Zone"} ${editorState.zones.length + 1}`;
    const payload = {
      name: defaultName,
      type: zType,
      shape: editorState.tool === "rectangle" ? "rectangle" : zType === "line" ? "line" : "polygon",
      color: $("zoneColorInput").value || "#22c55e",
      points: pts,
      class_filter: getFormClassFilter(),
    };

    try {
      pushUndo();
      const saved = await persistZoneCreate(payload);
      editorState.zones.push(saved);
      editorState.selectedZoneId = saved.zone_id;
      editorState.draftPoints = [];
      $("zoneNameInput").value = "";
      syncFormFromSelected();
      renderZoneList();
      renderCanvas();
      if (editorState.onZonesChangedCallback) editorState.onZonesChangedCallback(editorState.zones);
      await computeZoneStats();
    } catch (err) {
      editorState.undoStack.pop();
      updateUndoRedoButtons();
      notifyError(err.message);
    }
  }

  function renderOccupancyChart(zonesStats) {
    if (typeof Chart === "undefined") return;
    if (editorState.occupancyChart) {
      editorState.occupancyChart.destroy();
      editorState.occupancyChart = null;
    }

    const areaZones = (zonesStats || []).filter(
      (z) => z.type === "area" && z.occupancy_over_time && z.occupancy_over_time.timestamps_sec.length > 0
    );
    const canvas = $("zoneOccupancyChart");
    if (!canvas) return;

    const isDark = (document.documentElement.getAttribute("data-theme") || "dark") === "dark";
    const textColor = isDark ? "#cbd5e1" : "#334155";
    const gridColor = isDark ? "rgba(148,163,184,0.16)" : "rgba(15,23,42,0.1)";

    const labels = areaZones.length
      ? areaZones[0].occupancy_over_time.timestamps_sec.map((t) => `${t}s`)
      : ["0s"];
    const datasets = areaZones.map((z) => ({
      label: z.name,
      data: z.occupancy_over_time.counts,
      borderColor: z.color || "#22c55e",
      backgroundColor: "transparent",
      tension: 0.25,
      pointRadius: 1.5,
    }));

    editorState.occupancyChart = new Chart(canvas, {
      type: "line",
      data: { labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: textColor } } },
        scales: {
          x: { ticks: { maxTicksLimit: 10, color: textColor }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { precision: 0, color: textColor }, grid: { color: gridColor } },
        },
      },
    });
  }

  function renderZoneStatsUI(statsPayload) {
    const zList = (statsPayload && statsPayload.zones) || [];
    const cardsEl = $("zoneStatsCards");
    const tbody = $("zoneStatsTableBody");
    const eventsBody = $("zoneEventsTableBody");

    if (cardsEl) {
      cardsEl.innerHTML = "";
      zList.forEach((z) => {
        const card = document.createElement("div");
        card.className = "meta-item";
        card.style.borderColor = z.color || "var(--border)";
        const dwellTxt = z.type === "area" ? `Avg Dwell: ${z.avg_dwell_time_sec}s` : `Net: ${z.net ?? 0}`;
        card.innerHTML = `
          <span class="meta-label">${z.name} (${z.type})</span>
          <span class="meta-value">IN: ${z.entry_count} &bull; OUT: ${z.exit_count}</span>
          <small class="muted-note">${dwellTxt} &bull; Visited: ${z.unique_objects_visited}</small>
        `;
        cardsEl.appendChild(card);
      });
    }

    if (tbody) {
      tbody.innerHTML = "";
      if (zList.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No zones computed yet.</td></tr>`;
      } else {
        zList.forEach((z) => {
          const tr = document.createElement("tr");
          tr.innerHTML = `
            <td><span class="zone-swatch" style="background:${z.color}"></span> <strong>${z.name}</strong></td>
            <td>${z.type}</td>
            <td>${z.entry_count}</td>
            <td>${z.exit_count}</td>
            <td>${z.unique_objects_visited}</td>
            <td>${z.peak_occupancy ?? "-"}</td>
            <td>${z.avg_dwell_time_sec !== null ? `${z.avg_dwell_time_sec}s (max ${z.max_dwell_time_sec}s)` : "-"}</td>
          `;
          tbody.appendChild(tr);
        });
      }
    }

    const allEvents = (statsPayload && statsPayload.all_events) || [];
    if (eventsBody) {
      eventsBody.innerHTML = "";
      if (allEvents.length === 0) {
        eventsBody.innerHTML = `<tr><td colspan="5" class="empty-cell">No zone crossings or entries recorded.</td></tr>`;
      } else {
        allEvents.slice(0, 100).forEach((ev) => {
          const tr = document.createElement("tr");
          tr.className = "clickable-row";
          tr.innerHTML = `
            <td>${Number(ev.timestamp_sec || 0).toFixed(2)}s (f${ev.frame_index})</td>
            <td><strong>#${ev.track_id}</strong></td>
            <td style="text-transform:capitalize">${ev.class_name}</td>
            <td>${ev.zone_name}</td>
            <td><span class="badge badge-completed">${ev.event || ev.direction}</span></td>
          `;
          tr.addEventListener("click", () => {
            if (editorState.onSeekEventCallback) {
              editorState.onSeekEventCallback(ev.frame_index, ev.track_id);
            }
          });
          eventsBody.appendChild(tr);
        });
      }
    }

    renderOccupancyChart(zList);
    if (editorState.onZoneEventsCallback) {
      editorState.onZoneEventsCallback(allEvents);
    }
  }

  async function computeZoneStats() {
    if (!editorState.jobId) return;
    try {
      const res = await fetch(
        `/api/analysis/${encodeURIComponent(editorState.jobId)}/zones/compute`,
        { method: "POST" }
      );
      const data = await window.safeParseJson(res, "Zone request failed");
      if (!res.ok) throw new Error(data.detail || "Failed to compute zone statistics.");
      renderZoneStatsUI(data);
    } catch (err) {
      notifyError(err.message);
    }
  }

  function setTool(toolName) {
    editorState.tool = toolName;
    editorState.draftPoints = [];
    editorState.dragRectStart = null;
    document.querySelectorAll(".zone-tool-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tool === toolName);
    });
    const finishBtn = $("zoneFinishPolyBtn");
    if (finishBtn) finishBtn.classList.toggle("hidden", toolName !== "polygon");

    const hints = {
      polygon: "Click to place polygon vertices; double-click or click 'Finish Polygon' to complete.",
      rectangle: "Click and drag on the frame to draw a rectangle zone.",
      line: "Click two points on the frame to draw an IN/OUT counting line.",
      select: "Click a zone to select/move it. Drag white handles to move vertices, Shift+Click an edge midpoint to add a vertex, or Right-Click a vertex to delete it.",
    };
    if ($("zoneToolHint")) $("zoneToolHint").textContent = hints[toolName] || "";
    renderCanvas();
  }

  function bindCanvasEvents() {
    const canvas = editorState.canvas;
    if (!canvas || canvas.dataset.bound === "1") return;
    canvas.dataset.bound = "1";

    canvas.addEventListener("mousedown", (e) => {
      if (e.button === 2) return;
      const [ox, oy] = clientToOrig(e.clientX, e.clientY);

      if (editorState.tool === "rectangle") {
        editorState.dragRectStart = [ox, oy];
        editorState.draftPoints = [[ox, oy], [ox, oy], [ox, oy], [ox, oy]];
        renderCanvas();
        return;
      }

      if (editorState.tool === "select") {
        const sel = getSelectedZone();
        if (sel) {
          const pts = sel.points || [];
          // Check vertex handle hit
          for (let i = 0; i < pts.length; i += 1) {
            const [vx, vy] = origToCanvas(pts[i][0], pts[i][1]);
            const [cx, cy] = origToCanvas(ox, oy);
            if (Math.hypot(vx - cx, vy - cy) <= 10) {
              pushUndo();
              editorState.dragVertexIdx = i;
              return;
            }
          }
          // Shift+Click near edge midpoint adds a vertex to polygon
          if (e.shiftKey && sel.type === "area" && pts.length >= 3) {
            for (let i = 0; i < pts.length; i += 1) {
              const pA = origToCanvas(pts[i][0], pts[i][1]);
              const pB = origToCanvas(pts[(i + 1) % pts.length][0], pts[(i + 1) % pts.length][1]);
              const [cx, cy] = origToCanvas(ox, oy);
              if (Math.hypot((pA[0] + pB[0]) / 2 - cx, (pA[1] + pB[1]) / 2 - cy) <= 12) {
                pushUndo();
                sel.points.splice(i + 1, 0, [ox, oy]);
                persistZoneUpdate(sel).then(() => computeZoneStats()).catch((err) => notifyError(err.message));
                renderCanvas();
                return;
              }
            }
          }
        }

        const hit = hitTestZone(ox, oy);
        editorState.selectedZoneId = hit ? hit.zone_id : null;
        syncFormFromSelected();
        renderZoneList();
        if (hit) {
          pushUndo();
          editorState.isDraggingZone = true;
          editorState.dragLastOrig = [ox, oy];
        }
        renderCanvas();
      }
    });

    canvas.addEventListener("mousemove", (e) => {
      const [ox, oy] = clientToOrig(e.clientX, e.clientY);

      if (editorState.tool === "rectangle" && editorState.dragRectStart) {
        const [x0, y0] = editorState.dragRectStart;
        editorState.draftPoints = [
          [x0, y0],
          [ox, y0],
          [ox, oy],
          [x0, oy],
        ];
        renderCanvas();
        return;
      }

      if (editorState.tool === "select") {
        const sel = getSelectedZone();
        if (!sel) return;
        if (editorState.dragVertexIdx >= 0) {
          sel.points[editorState.dragVertexIdx] = snapOrig(ox, oy);
          renderCanvas();
        } else if (editorState.isDraggingZone && editorState.dragLastOrig) {
          const dx = ox - editorState.dragLastOrig[0];
          const dy = oy - editorState.dragLastOrig[1];
          sel.points = sel.points.map(([px, py]) => snapOrig(px + dx, py + dy));
          editorState.dragLastOrig = [ox, oy];
          renderCanvas();
        }
      }
    });

    canvas.addEventListener("mouseup", async () => {
      if (editorState.tool === "rectangle" && editorState.dragRectStart) {
        const [x0, y0] = editorState.dragRectStart;
        const p2 = editorState.draftPoints[2];
        editorState.dragRectStart = null;
        if (Math.abs(p2[0] - x0) >= 8 && Math.abs(p2[1] - y0) >= 8) {
          await finishDraftPolygonOrLine("area");
        } else {
          editorState.draftPoints = [];
          renderCanvas();
        }
        return;
      }

      if (editorState.dragVertexIdx >= 0 || editorState.isDraggingZone) {
        editorState.dragVertexIdx = -1;
        editorState.isDraggingZone = false;
        editorState.dragLastOrig = null;
        const sel = getSelectedZone();
        if (sel) {
          try {
            await persistZoneUpdate(sel);
            if (editorState.onZonesChangedCallback) editorState.onZonesChangedCallback(editorState.zones);
            await computeZoneStats();
          } catch (err) {
            notifyError(err.message);
          }
        }
      }
    });

    canvas.addEventListener("click", async (e) => {
      const [ox, oy] = clientToOrig(e.clientX, e.clientY);
      if (editorState.tool === "polygon") {
        editorState.draftPoints.push([ox, oy]);
        renderCanvas();
      } else if (editorState.tool === "line") {
        editorState.draftPoints.push([ox, oy]);
        renderCanvas();
        if (editorState.draftPoints.length === 2) {
          await finishDraftPolygonOrLine("line");
        }
      }
    });

    canvas.addEventListener("dblclick", async (e) => {
      e.preventDefault();
      if (editorState.tool === "polygon") {
        // Remove duplicate click point added right before dblclick if very close
        const pts = editorState.draftPoints;
        if (pts.length >= 2) {
          const a = pts[pts.length - 1];
          const b = pts[pts.length - 2];
          if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 6) pts.pop();
        }
        await finishDraftPolygonOrLine("area");
      }
    });

    // Right-click deletes a vertex if polygon has > 3 points
    canvas.addEventListener("contextmenu", async (e) => {
      e.preventDefault();
      if (editorState.tool !== "select") return;
      const sel = getSelectedZone();
      if (!sel || sel.type !== "area" || sel.points.length <= 3) return;
      const [ox, oy] = clientToOrig(e.clientX, e.clientY);
      const [cx, cy] = origToCanvas(ox, oy);
      for (let i = 0; i < sel.points.length; i += 1) {
        const [vx, vy] = origToCanvas(sel.points[i][0], sel.points[i][1]);
        if (Math.hypot(vx - cx, vy - cy) <= 12) {
          pushUndo();
          sel.points.splice(i, 1);
          try {
            await persistZoneUpdate(sel);
            renderCanvas();
            await computeZoneStats();
          } catch (err) {
            notifyError(err.message);
          }
          break;
        }
      }
    });
  }

  function bindToolbarEvents() {
    if (document.body.dataset.zoneToolbarBound === "1") return;
    document.body.dataset.zoneToolbarBound = "1";

    document.querySelectorAll(".zone-tool-btn").forEach((btn) => {
      btn.addEventListener("click", () => setTool(btn.dataset.tool));
    });

    $("zoneFinishPolyBtn").addEventListener("click", () => finishDraftPolygonOrLine("area"));
    $("zoneComputeBtn").addEventListener("click", computeZoneStats);

    $("zoneUpdatePropsBtn").addEventListener("click", async () => {
      const sel = getSelectedZone();
      if (!sel) return;
      pushUndo();
      sel.name = ($("zoneNameInput").value || "").trim() || sel.name;
      sel.color = $("zoneColorInput").value || sel.color;
      sel.class_filter = getFormClassFilter();
      try {
        await persistZoneUpdate(sel);
        renderZoneList();
        renderCanvas();
        if (editorState.onZonesChangedCallback) editorState.onZonesChangedCallback(editorState.zones);
        await computeZoneStats();
      } catch (err) {
        notifyError(err.message);
      }
    });

    $("zoneDuplicateBtn").addEventListener("click", async () => {
      const sel = getSelectedZone();
      if (!sel) return;
      const copy = {
        name: `${sel.name} (Copy)`,
        type: sel.type,
        shape: sel.shape,
        color: sel.color,
        points: sel.points.map(([x, y]) => snapOrig(x + 25, y + 25)),
        class_filter: [...(sel.class_filter || [])],
      };
      try {
        pushUndo();
        const saved = await persistZoneCreate(copy);
        editorState.zones.push(saved);
        editorState.selectedZoneId = saved.zone_id;
        syncFormFromSelected();
        renderZoneList();
        renderCanvas();
        if (editorState.onZonesChangedCallback) editorState.onZonesChangedCallback(editorState.zones);
        await computeZoneStats();
      } catch (err) {
        notifyError(err.message);
      }
    });

    $("zoneDeleteBtn").addEventListener("click", async () => {
      const sel = getSelectedZone();
      if (!sel) return;
      try {
        pushUndo();
        const res = await fetch(
          `/api/analysis/${encodeURIComponent(editorState.jobId)}/zones/${encodeURIComponent(sel.zone_id)}`,
          { method: "DELETE" }
        );
        if (!res.ok) {
          const d = await window.safeParseJson(res, "Failed to delete zone");
          throw new Error(d.detail || "Failed to delete zone.");
        }
        editorState.zones = editorState.zones.filter((z) => z.zone_id !== sel.zone_id);
        editorState.selectedZoneId = null;
        syncFormFromSelected();
        renderZoneList();
        renderCanvas();
        if (editorState.onZonesChangedCallback) editorState.onZonesChangedCallback(editorState.zones);
        await computeZoneStats();
      } catch (err) {
        notifyError(err.message);
      }
    });

    $("zoneClearAllBtn").addEventListener("click", async () => {
      if (!editorState.jobId) return;
      try {
        pushUndo();
        await fetch(`/api/analysis/${encodeURIComponent(editorState.jobId)}/zones`, {
          method: "DELETE",
        });
        editorState.zones = [];
        editorState.selectedZoneId = null;
        editorState.draftPoints = [];
        syncFormFromSelected();
        renderZoneList();
        renderCanvas();
        if (editorState.onZonesChangedCallback) editorState.onZonesChangedCallback([]);
        renderZoneStatsUI({ zones: [], all_events: [] });
      } catch (err) {
        notifyError(err.message);
      }
    });

    $("zoneUndoBtn").addEventListener("click", async () => {
      if (editorState.undoStack.length === 0) return;
      editorState.redoStack.push(cloneZones(editorState.zones));
      const prev = editorState.undoStack.pop();
      updateUndoRedoButtons();
      try {
        await syncAllZonesToServer(prev);
        editorState.selectedZoneId = null;
        syncFormFromSelected();
        renderZoneList();
        renderCanvas();
        await computeZoneStats();
      } catch (err) {
        notifyError(err.message);
      }
    });

    $("zoneRedoBtn").addEventListener("click", async () => {
      if (editorState.redoStack.length === 0) return;
      editorState.undoStack.push(cloneZones(editorState.zones));
      const next = editorState.redoStack.pop();
      updateUndoRedoButtons();
      try {
        await syncAllZonesToServer(next);
        editorState.selectedZoneId = null;
        syncFormFromSelected();
        renderZoneList();
        renderCanvas();
        await computeZoneStats();
      } catch (err) {
        notifyError(err.message);
      }
    });

    $("zoneExportBtn").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify({ zones: editorState.zones }, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${editorState.jobId || "analysis"}_zones.json`;
      a.click();
      URL.revokeObjectURL(url);
    });

    $("zoneImportInput").addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      try {
        const text = await file.text();
        const parsed = JSON.parse(text);
        const zonesList = Array.isArray(parsed) ? parsed : parsed.zones;
        if (!Array.isArray(zonesList)) throw new Error("Invalid zones JSON format.");
        pushUndo();
        await syncAllZonesToServer(zonesList);
        editorState.selectedZoneId = null;
        syncFormFromSelected();
        renderZoneList();
        renderCanvas();
        await computeZoneStats();
      } catch (err) {
        notifyError(err.message || "Failed to import zones JSON.");
      } finally {
        e.target.value = "";
      }
    });
  }

  async function loadForJob(jobId, snapshotImg, callbacks) {
    editorState.jobId = jobId;
    editorState.snapshotImg = snapshotImg;
    editorState.canvas = $("zoneEditorCanvas");
    editorState.draftPoints = [];
    editorState.selectedZoneId = null;
    editorState.undoStack = [];
    editorState.redoStack = [];
    editorState.onZonesChangedCallback = callbacks.onZonesChanged || null;
    editorState.onZoneEventsCallback = callbacks.onZoneEvents || null;
    editorState.onErrorCallback = callbacks.onError || null;
    editorState.onSeekEventCallback = callbacks.onSeekEvent || null;

    bindCanvasEvents();
    bindToolbarEvents();
    updateUndoRedoButtons();
    if (snapshotImg && snapshotImg.decode) {
      await snapshotImg.decode().catch(() => {});
    }
    setTool("polygon");
    requestAnimationFrame(() => renderCanvas());

    try {
      const res = await fetch(`/api/analysis/${encodeURIComponent(jobId)}/zones`);
      const data = await window.safeParseJson(res, "Zone request failed");
      if (!res.ok) throw new Error(data.detail || "Failed to load saved zones.");
      editorState.zones = data.zones || [];
      editorState.origWidth = data.original_width || 640;
      editorState.origHeight = data.original_height || 360;
      syncFormFromSelected();
      renderZoneList();
      renderCanvas();
      if (editorState.onZonesChangedCallback) editorState.onZonesChangedCallback(editorState.zones);

      if (editorState.zones.length > 0) {
        const stRes = await fetch(`/api/analysis/${encodeURIComponent(jobId)}/zones/stats`);
        if (stRes.ok) {
          const stData = await window.safeParseJson(stRes, "Failed to load zone stats");
          renderZoneStatsUI(stData);
        }
      } else {
        renderZoneStatsUI({ zones: [], all_events: [] });
      }
    } catch (err) {
      notifyError(err.message);
    }
  }

  window.VisionZones = {
    loadForJob,
    getZones() {
      return editorState.zones;
    },
  };
})();
