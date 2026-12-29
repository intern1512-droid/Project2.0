/* Alerts & Watchlist. Only reads existing APIs; changes nothing on the server. */
(() => {
  const $ = (id) => document.getElementById(id);
  const view = $("view-settings");
  if (!view) return;
  let vehicles = [];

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
    $("alertRows").replaceChildren(...vehicles.map((v) => {
      const flags = [];
      if (v.plate && watch.includes(v.plate)) {
        flags.push("Watchlist");
        alerts.push(`${place}: watchlist plate ${v.plate} seen at ${clock(v.first)}`);
      }
      if (v.speed !== null && v.speed > speedLimit) {
        flags.push("Possible overspeed");
        alerts.push(`${place}: ${v.plate || "plate not readable"}, about ${Math.round(v.speed)} km/h at ${clock(v.first)} (estimate)`);
      }
      const row = el("tr");
      [v.plate || "Not readable", v.type, clock(v.first), v.speed === null ? "-" : Math.round(v.speed) + " km/h"]
        .forEach((text) => row.append(el("td", text)));
      // Every vehicle gets a message: red for a problem, green otherwise.
      let message = flags.join(", "), color = "#dc2626";
      if (!message) {
        color = "#15803d";
        if (v.speed === null) { message = "Speed not measured"; color = ""; }
        else message = Math.round(v.speed) === 0 ? "No movement measured" : "Within speed limit";
      }
      const cell = el("td", message);
      cell.style.color = color;
      cell.style.fontWeight = "600";
      row.append(cell);
      return row;
    }));
    const peak = mostAtOnce();
    if (peak > crowdLimit) alerts.unshift(`${place}: congestion, ${peak} vehicles at once`);
    $("alertList").replaceChildren(...(alerts.length ? alerts : ["No alerts."]).map((t) => el("li", t)));
  }

  function drawPlates() {
    const plates = [...new Set(vehicles.map((v) => v.plate).filter(Boolean))];
    $("alertPlates").replaceChildren(...plates.map((plate) => {
      const label = el("label"), box = el("input");
      box.type = "checkbox";
      box.checked = load("vt_watchlist", []).includes(plate);
      box.onchange = () => {
        const rest = load("vt_watchlist", []).filter((p) => p !== plate);
        save("vt_watchlist", box.checked ? [...rest, plate] : rest);
        render();
      };
      label.style.display = "block";
      label.append(box, " " + plate);
      return label;
    }));
    if (!plates.length) $("alertPlates").textContent = "No number plates were read in this video.";
  }

  async function showVideo() {
    const id = $("alertVideo").value;
    vehicles = [];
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
