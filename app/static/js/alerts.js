/* Alerts & Watchlist. Only reads existing APIs; changes nothing on the server. */
(() => {
  const $ = (id) => document.getElementById(id);
  const view = $("view-settings");
  if (!view) return;
  let vehicles = [], filter = "All", page = 0;
  const PER_PAGE = 10;

  view.innerHTML = `
  <style>
    #view-settings .va-card{border:1px solid rgba(128,128,160,.28);border-radius:14px;padding:16px;margin-top:14px;min-width:0}
    #view-settings .va-grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(170px,1fr))}
    #view-settings .va-two{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
    #view-settings input:not([type=checkbox]),#view-settings select,#view-settings button{font:inherit;color:inherit;background:transparent;border:1px solid rgba(128,128,160,.4);border-radius:8px;padding:8px 10px}
    #view-settings option{color:#111;background:#fff}
    #view-settings .va-grid input,#view-settings .va-grid select{display:block;width:100%;margin-top:4px}
    #view-settings button[aria-pressed=true]{border-color:#6366f1;color:#6366f1;font-weight:600}
    #view-settings button:disabled{opacity:.4}
    #view-settings .va-stat b{display:block;font-size:28px}
    #view-settings .va-scroll{max-height:240px;overflow:auto;margin-top:8px}
    #view-settings .va-bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}
    #view-settings table{width:100%;border-collapse:collapse;min-width:600px}
    #view-settings th,#view-settings td{text-align:left;padding:10px;border-bottom:1px solid rgba(128,128,160,.25)}
    #view-settings .va-plate{display:inline-block;padding:3px 14px;border:2px solid #222;border-radius:6px;background:#f2f2ee;color:#111;font:700 15px ui-monospace,Consolas,monospace;letter-spacing:2px;white-space:nowrap}
    #view-settings .va-pill{display:inline-block;margin:2px 4px 2px 0;padding:4px 12px;border:1px solid currentColor;border-radius:99px;font-size:12.5px;font-weight:600;white-space:nowrap}
    #view-settings #alertList li{padding:7px 0;border-bottom:1px solid rgba(128,128,160,.2)}
  </style>
  <h2>Alerts &amp; Watchlist</h2>
  <p id="alertStatus"></p>
  <div class="va-card va-grid">
    <label>Video<select id="alertVideo"></select></label>
    <label>Location<input id="alertPlace"></label>
    <label>Speed limit (km/h)<input id="alertSpeed" type="number" min="1" value="80"></label>
    <label>Congestion: vehicles at once<input id="alertCrowd" type="number" min="1" value="25"></label>
  </div>
  <div class="va-grid" id="alertStats"></div>
  <div class="va-two">
    <div class="va-card"><h3>Number plate watchlist</h3>
      <input id="alertSearch" placeholder="Find a plate" aria-label="Find a plate">
      <div class="va-bar"><label><input type="checkbox" id="alertAll"> Select all</label><span id="alertCount"></span></div>
      <div class="va-scroll va-bar" id="alertPlates"></div></div>
    <div class="va-card"><h3>Alerts</h3><ul class="va-scroll" id="alertList"></ul></div>
  </div>
  <div class="va-card"><h3>Vehicles in this video</h3>
    <div class="va-bar" id="alertTabs"></div>
    <div style="overflow-x:auto"><table><thead><tr><th>Number plate</th><th>Type</th><th>First seen</th><th>Est. speed</th><th>Alert</th></tr></thead><tbody id="alertRows"></tbody></table></div>
    <div class="va-bar"><button type="button" id="alertPrev">Previous</button><span id="alertPage"></span><button type="button" id="alertNext">Next</button></div>
    <small>Speeds are rough estimates. Do not use them as proof.</small></div>`;

  const load = (key, fallback) => {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
  };
  const save = (key, value) => localStorage.setItem(key, JSON.stringify(value));
  const get = async (url) => {
    const res = await fetch(url);
    if (!res.ok) throw new Error("Could not load " + url);
    return res.json();
  };
  const el = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const num = (v) => (v === undefined || v === null || v === "" ? null : Number(v));
  const clock = (s) => (s === null ? "-" : String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(Math.floor(s % 60)).padStart(2, "0"));

  function mostAtOnce() {
    const events = [];
    vehicles.forEach((v) => {
      if (v.first !== null && v.last !== null) events.push([v.first, 1], [v.last, -1]);
    });
    events.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
    let now = 0, max = 0;
    events.forEach(([, step]) => { now += step; max = Math.max(max, now); });
    return max;
  }

  function render() {
    const watch = load("vt_watchlist", []);
    const speedLimit = Number($("alertSpeed").value);
    const crowdLimit = Number($("alertCrowd").value);
    const place = $("alertPlace").value.trim() || "Location not entered";
    const alerts = [];
    const rows = vehicles.map((v) => {
      const flags = [];
      if (v.plate && watch.includes(v.plate)) {
        flags.push("Watchlist");
        alerts.push(`${place}: watchlist plate ${v.plate} seen at ${clock(v.first)}`);
      }
      if (v.speed !== null && v.speed > speedLimit) {
        flags.push("Possible overspeed");
        alerts.push(`${place}: ${v.plate || "plate not readable"}, about ${Math.round(v.speed)} km/h at ${clock(v.first)} (estimate)`);
      }
      return { ...v, flags };
    });

    const sets = {
      "All": rows,
      "With alerts": rows.filter((v) => v.flags.length),
      "Plate read": rows.filter((v) => v.plate),
      "Not readable": rows.filter((v) => !v.plate),
    };
    $("alertTabs").replaceChildren(...Object.keys(sets).map((name) => {
      const button = el("button", `${name} (${sets[name].length})`);
      button.type = "button";
      button.setAttribute("aria-pressed", String(name === filter));
      button.onclick = () => { filter = name; page = 0; render(); };
      return button;
    }));
    const list = sets[filter], pages = Math.max(1, Math.ceil(list.length / PER_PAGE));
    page = Math.max(0, Math.min(page, pages - 1));
    $("alertPage").textContent = `Page ${page + 1} of ${pages}`;
    $("alertPrev").disabled = page === 0;
    $("alertNext").disabled = page >= pages - 1;

    const pill = (text, color) => {
      const node = el("span", text);
      node.className = "va-pill";
      node.style.color = color;
      return node;
    };
    $("alertRows").replaceChildren(...list.slice(page * PER_PAGE, (page + 1) * PER_PAGE).map((v) => {
      const row = el("tr"), cell = el("td");
      const plateCell = el("td", v.plate ? undefined : "Not readable");
      if (v.plate) {
        const badge = el("span", v.plate);
        badge.className = "va-plate";
        plateCell.append(badge);
      }
      row.append(plateCell);
      [v.type, clock(v.first), v.speed === null ? "-" : Math.round(v.speed) + " km/h"]
        .forEach((text) => row.append(el("td", text)));
      v.flags.forEach((f) => cell.append(f === "Watchlist" ? pill("\u{1F441} Watchlist", "#d97706") : pill("\u26A0 Possible overspeed", "#dc2626")));
      if (!v.flags.length) {
        if (v.speed === null) cell.append(pill("Speed not measured", "#808098"));
        else if (Math.round(v.speed) === 0) cell.append(pill("\u23F8 No movement measured", "#808098"));
        else cell.append(pill("\u2713 Within speed limit", "#16a34a"));
      }
      row.append(cell);
      return row;
    }));

    $("alertStats").replaceChildren(...[
      ["Vehicles", rows.length],
      ["Plates read", sets["Plate read"].length],
      ["Watchlist hits", rows.filter((v) => v.flags.includes("Watchlist")).length],
      ["Possible overspeed", rows.filter((v) => v.flags.includes("Possible overspeed")).length],
    ].map(([label, value]) => {
      const card = el("div");
      card.className = "va-card va-stat";
      card.append(el("b", value), el("span", label));
      return card;
    }));
    const peak = mostAtOnce();
    if (peak > crowdLimit) alerts.unshift(`${place}: congestion, ${peak} vehicles at once`);
    $("alertList").replaceChildren(...(alerts.length ? alerts : ["No alerts."]).map((t) => el("li", t)));
  }

  const allPlates = () => [...new Set(vehicles.map((v) => v.plate).filter(Boolean))];
  const shownPlates = () => {
    const query = $("alertSearch").value.trim().toUpperCase();
    return allPlates().filter((p) => p.toUpperCase().includes(query));
  };
  function setWatched(plates, on) {
    const rest = load("vt_watchlist", []).filter((p) => !plates.includes(p));
    save("vt_watchlist", on ? [...rest, ...plates] : rest);
    drawPlates();
    render();
  }
  function drawPlates() {
    const shown = shownPlates(), watch = load("vt_watchlist", []);
    const on = shown.filter((p) => watch.includes(p)).length;
    $("alertAll").checked = on > 0 && on === shown.length;
    $("alertAll").indeterminate = on > 0 && on < shown.length;
    $("alertAll").disabled = !shown.length;
    $("alertCount").textContent = `(${on} of ${shown.length} selected)`;
    $("alertPlates").replaceChildren(...shown.map((plate) => {
      const watched = watch.includes(plate);
      const button = el("button", (watched ? "\u2713 " : "") + plate);
      button.type = "button";
      button.setAttribute("aria-pressed", String(watched));
      button.onclick = () => setWatched([plate], !watched);
      return button;
    }));
    if (!shown.length) $("alertPlates").textContent = allPlates().length ? "No matching plate." : "No number plates were read in this video.";
  }

  async function showVideo() {
    const id = $("alertVideo").value;
    vehicles = [];
    page = 0;
    $("alertSearch").value = "";
    $("alertPlace").value = load("vt_places", {})[id] || "";
    $("alertStatus").textContent = id ? "Loading..." : "No completed videos yet. Upload and analyse one first.";
    drawPlates();
    render();
    if (!id) return;
    const path = "/api/results/" + encodeURIComponent(id);
    try {
      const [results, recovery] = await Promise.all([get(path), get(path + "/recovery").catch(() => ({ vehicles: [] }))]);
      if ($("alertVideo").value !== id) return;
      const corrected = new Map((recovery.vehicles || []).map((v) => [v.track_id, v.final_text]));
      vehicles = (results.vehicles || []).map((o) => ({
        plate: corrected.get(o.track_id) || o.plate_text || "",
        type: o.class_name,
        first: num(o.first_seen_sec),
        last: num(o.last_seen_sec),
        speed: num(o.estimated_speed_kmh),
      }));
      $("alertStatus").textContent = `${vehicles.length} vehicles found.`;
    } catch (error) {
      $("alertStatus").textContent = error.message;
    }
    drawPlates();
    render();
  }

  async function refresh() {
    const select = $("alertVideo"), previous = select.value;
    try {
      const data = await get("/api/history?limit=200");
      select.replaceChildren(...data.items.filter((i) => i.status === "completed").map((i) => {
        const option = el("option", i.filename || i.job_id);
        option.value = i.job_id;
        return option;
      }));
      if ([...select.options].some((o) => o.value === previous)) select.value = previous;
      await showVideo();
    } catch (error) {
      $("alertStatus").textContent = error.message;
    }
  }

  $("alertVideo").onchange = showVideo;
  $("alertSearch").oninput = drawPlates;
  $("alertAll").onchange = () => setWatched(shownPlates(), $("alertAll").checked);
  $("alertPrev").onclick = () => { page -= 1; render(); };
  $("alertNext").onclick = () => { page += 1; render(); };
  $("alertPlace").oninput = () => {
    save("vt_places", { ...load("vt_places", {}), [$("alertVideo").value]: $("alertPlace").value });
    render();
  };
  [["alertSpeed", "vt_speed"], ["alertCrowd", "vt_crowd"]].forEach(([id, key]) => {
    $(id).value = load(key, $(id).value);
    $(id).oninput = () => { save(key, $(id).value); render(); };
  });
  document.querySelector('.nav-btn[data-view="settings"]').addEventListener("click", refresh);
})();