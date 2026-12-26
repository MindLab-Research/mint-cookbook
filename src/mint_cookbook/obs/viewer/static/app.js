// MinT Cookbook viewer. Plain JavaScript, no dependencies, no network beyond the page's own origin.
// Nothing from a run is trusted. Every `${...}` in an HTML template is one of: esc(...) or a number
// formatter; a value that is a number or a boolean by construction; or a fragment built the same way.
// A template that is plain text and not HTML (a key, a URL, a textContent) is tagged `txt`, and its value
// goes through esc() before it reaches the page. tests/unit/obs/viewer/js_templates.py checks all of this.
"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (v) => String(v ?? "").replace(/[&<>"'`]/g, (c) => `&#${c.charCodeAt(0)};`);
  const txt = (strings, ...values) => strings.reduce((out, part, i) => out + String(values[i - 1]) + part);
  // Rows are read as they were logged: a missing or misshapen field is an empty list, never an exception.
  const arr = (v) => Array.isArray(v) ? v : [];
  const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
  // A run id or a metric name is a key the run chose: `constructor` must find nothing, not `Object.prototype`.
  const own = (map, key) => isObj(map) && Object.hasOwn(map, key) ? map[key] : undefined;
  const bare = () => Object.create(null);  // a map keyed by such names
  const REFRESH_S = 5;
  const TABS = [["overview", "Overview"], ["trajectories", "Trajectories"], ["audit", "Token Audit"],
    ["timeline", "Timeline"]];
  const MODES = [["weight", "Weight / Loss Mask"], ["drift", "|log q \u2212 log p| Drift"],
    ["ratio", "Importance Ratio & MIS"], ["version", "Policy Version Span"]];
  const cellClass = (kind) => kind === "+" ? "pos" : kind === "0" ? "zero" : kind === "?" ? "nov" : kind === "x" ? "err" : "";
  const cellName = (kind) => kind === "+" ? "verdict, positive reward" : kind === "0" ? "verdict, reward 0 or less"
    : kind === "?" ? "no verdict" : kind === "x" ? "infrastructure failure" : "";
  const PHASES = [["rollout", "Rollout"], ["train", "Train"], ["publish", "Save / publish"]];
  const FLAGS = [["truncated", "truncated"], ["think_open", "think left open"], ["audited", "has a token audit"]];
  const STATUSES = ["verdict", "no_verdict", "infra_failure"];
  const SLOTS = 8, LIST_LIMIT = 500, GANTT_LIMIT = 3000, PIN_LIMIT = 48, CMP_SHOWN = 6;
  const PIN_KEY = "mint-obs-pins";
  // The six Overview panels share one geometry, so that one step sits at one x in all of them.
  const PW = 460, PH = 200, PL = 48, PR = 48, PT = 14, PB = 24, BAR_LABELS = 136;
  const DASHES = ["6 4", "2 3", "10 3 2 3", "1 4", "8 2 2 2", "12 4", "4 2"];
  const statusBadge = (status, statusDetail) => `<span class="badge ${esc(status)}"` +
    `${statusDetail ? ` data-tip="${esc(statusDetail)}"` : ""}>${esc(status)}</span>`;
  const noFilter = () => ({ step: "", status: "", reward: "", tag: "", task: "", flag: "", breaks: false });

  // The offline export carries the API's answers in a JSON block; the live page fetches them.
  const bundleNode = $("bundle");
  const BUNDLE = bundleNode ? JSON.parse(bundleNode.textContent) : null;

  const S = {
    runs: [], run: null, cmp: [], tab: "overview", step: null, sel: null, seg: 0, mode: "weight", group: false,
    snap: bare(), index: bare(), trace: bare(), detail: bare(), audit: bare(), colors: bare(), charts: bare(),
    panels: bare(), details: bare(), view: null, pendingRender: false, blurred: null,
    f: noFilter(), metricFilter: "", gantt: "step", ema: false, explorer: false, pins: [],
    auto: true, countdown: REFRESH_S, lastOk: null, error: null, busy: false, token: null,
  };
  const detailKey = (k) => txt`${S.run ?? ""}:${k}`;
  const isDetailOpen = (k, fallback = false) => {
    const storedOpen = own(S.details, detailKey(k));
    return storedOpen === undefined ? fallback : Boolean(storedOpen);
  };
  const isSelectingText = () => {
    const sel = window.getSelection?.();
    return Boolean(sel && !sel.isCollapsed && String(sel).length > 0);
  };

  // ----- data -----

  class Missing extends Error {}

  async function api(route, params = {}) {
    if (BUNDLE) {
      if (route === "runs") return BUNDLE.runs;
      const perRun = own(own(BUNDLE, route), params.run);
      const value = route === "rollout" || route === "audit" ? own(perRun, String(params.i)) : perRun;
      if (value === undefined) throw new Missing("not included in this export");
      return value;
    }
    const response = await fetch(txt`/api/${route}?${new URLSearchParams(params)}`, { cache: "no-store" });
    if (!response.ok) throw new Error(txt`${route}: HTTP ${response.status}`);
    return route === "csv" ? response.text() : response.json();
  }

  const watched = () => [S.run, ...S.cmp].filter(Boolean);

  async function refresh(force, fromAuto = false) {
    if (S.busy) return;
    S.busy = true;
    let changed = Boolean(force);
    try {
      const listing = await api("runs");
      if (JSON.stringify(listing.runs) !== JSON.stringify(S.runs)) changed = true;
      S.runs = listing.runs;
      const ids = S.runs.map((run) => run.id);
      if (!ids.includes(S.run)) {
        S.run = [...S.runs].sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0))[0]?.id ?? null;
        changed = true;
      }
      S.cmp = S.cmp.filter((id) => ids.includes(id) && id !== S.run);
      for (const id of watched()) {
        const since = S.snap[id]?.version;
        const snapshot = await api("snapshot", since && !BUNDLE ? { run: id, since } : { run: id });
        if (!snapshot.unchanged && snapshot.version !== since) {
          S.snap[id] = snapshot;
          changed = true;
        }
      }
      const snap = S.snap[S.run];
      if (snap && (S.tab === "trajectories" || S.tab === "audit") && S.index[S.run]?.snap !== snap.version) {
        const index = await api("rollouts", { run: S.run });
        S.index[S.run] = { ...index, snap: snap.version };
        changed = true;
      }
      if (snap && S.tab === "timeline" && S.trace[S.run]?.events !== snap.num_events) {
        const trace = await api("trace", { run: S.run });
        S.trace[S.run] = { trace, events: snap.num_events };
        changed = true;
      }
      S.lastOk = new Date();
      if (S.error) changed = true;
      S.error = null;
    } catch (error) {
      S.error = String(error.message || error);
      changed = true;
    } finally {
      S.busy = false;
    }
    S.countdown = REFRESH_S;
    if (changed) render(fromAuto);
    else chrome();
  }

  // ----- formatting -----

  const isNum = (v) => typeof v === "number" && Number.isFinite(v);
  function num(v, digits = 3) {
    if (!isNum(v)) return "\u2013";
    if (Number.isInteger(v)) return v.toLocaleString("en-US");
    const a = Math.abs(v);
    if (a >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: 1 });
    if (a !== 0 && a < 0.001) return v.toExponential(2);
    return String(Number(v.toPrecision(digits + (a >= 1 ? Math.floor(Math.log10(a)) : 0))));
  }
  const compact = (v) => !isNum(v) ? "\u2013" : Math.abs(v) >= 1e6 ? `${(v / 1e6).toFixed(2)}M`
    : Math.abs(v) >= 1e4 ? `${(v / 1e3).toFixed(1)}k` : num(v);
  const pct = (v) => !isNum(v) ? "\u2013" : `${(v * 100).toFixed(v > 0 && v < 0.1 ? 1 : 0)}%`;
  const secs = (v) => !isNum(v) ? "\u2013" : v < 60 ? `${v.toFixed(1)} s` : v < 3600
    ? `${Math.floor(v / 60)}m ${Math.round(v % 60)}s` : `${Math.floor(v / 3600)}h ${Math.round((v % 3600) / 60)}m`;
  const clock = (d) => d.toLocaleTimeString("en-GB");
  const version = (lo, hi) => lo == null && hi == null ? "" : lo === hi || hi == null ? `v${esc(lo)}`
    : `v${esc(lo)}\u2013v${esc(hi)}`;
  const copyButton = (text, label = "copy") =>
    `<button class="copy" data-act="copy" data-copy="${esc(text)}" title="Copy to the clipboard">${esc(label)}</button>`;
  const cellHtml = (kind) => `<span class="cell ${cellClass(kind)}">${esc(kind)}</span>`;

  function colorOf(id) {
    if (!Object.hasOwn(S.colors, id)) {
      const used = new Set(watched().filter((other) => other !== id).map((other) => S.colors[other]));
      let slot = 1;
      while (used.has(slot) && slot < SLOTS) slot += 1;
      S.colors[id] = slot;
    }
    return `var(--s${esc(S.colors[id])})`;
  }

  // ----- URL state: #tab=..&run=..&cmp=..&step=..&i=..&seg=..&mode=..&ema=1&explorer=1 (a query string works
  // too). `step` is the locked step. `tab=metrics` is the old Metrics tab: the Overview with its explorer open.

  function readUrl() {
    const p = new URLSearchParams(location.search);
    for (const [key, value] of new URLSearchParams(location.hash.slice(1))) {
      if (key === "cmp") continue;
      p.set(key, value);
    }
    const cmp = [...new URLSearchParams(location.hash.slice(1)).getAll("cmp"),
      ...new URLSearchParams(location.search).getAll("cmp")];
    if (TABS.some(([id]) => id === p.get("tab"))) S.tab = p.get("tab");
    else if (p.get("tab") === "metrics") S.tab = "overview";
    S.explorer = p.get("explorer") === "1" || p.get("tab") === "metrics";
    S.ema = p.get("ema") === "1";
    if (p.get("run")) S.run = p.get("run");
    S.cmp = [...new Set(cmp)].filter((id) => id !== S.run).slice(0, SLOTS - 1);
    S.step = p.has("step") && /^\d+$/.test(p.get("step")) ? Number(p.get("step")) : null;
    S.sel = p.has("i") && /^\d+$/.test(p.get("i")) ? Number(p.get("i")) : null;
    S.seg = p.has("seg") && /^\d+$/.test(p.get("seg")) ? Number(p.get("seg")) : 0;
    if (MODES.some(([id]) => id === p.get("mode"))) S.mode = p.get("mode");
    if (p.get("group") === "1") S.group = true;
  }

  function writeUrl() {
    const p = new URLSearchParams();
    p.set("tab", S.tab);
    if (S.run) p.set("run", S.run);
    for (const id of S.cmp) p.append("cmp", id);
    if (S.step != null) p.set("step", S.step);
    if (S.sel != null && (S.tab === "trajectories" || S.tab === "audit")) p.set("i", S.sel);
    if (S.ema) p.set("ema", "1");
    if (S.explorer && S.tab === "overview") p.set("explorer", "1");
    if (S.tab === "audit") {
      p.set("seg", S.seg);
      p.set("mode", S.mode);
    }
    if (S.group && S.tab === "trajectories") p.set("group", "1");
    try {
      const nextHash = txt`#${p}`;
      if (location.hash !== nextHash) history.replaceState(null, "", nextHash);
    } catch (error) { /* a sandboxed page may refuse; the view still works */ }
  }

  // ----- chrome: run pickers, tabs, freshness -----

  function chrome() {
    const select = $("run");
    const options = S.runs.map((run) => `<option value="${esc(run.id)}"${run.id === S.run ? " selected" : ""}>` +
      `${esc(run.id)}${run.status === "running" ? "  \u25cf" : ""}</option>`).join("");
    if (select.dataset.html !== options) {
      select.innerHTML = options || "<option>no run</option>";
      select.dataset.html = options;
    }
    select.value = S.run ?? "";
    const others = S.runs.filter((run) => run.id !== S.run);
    $("compare").hidden = !others.length;
    $("compare-label").textContent = S.cmp.length ? txt`Compare (${S.cmp.length})` : "Compare";
    const list = others.map((run) => `<label><input type="checkbox" data-cmp="${esc(run.id)}"` +
      `${S.cmp.includes(run.id) ? " checked" : ""} /><span class="mono">${esc(run.id)}</span>` +
      `${statusBadge(run.status, run.status_detail)}</label>`).join("");
    if ($("compare-list").dataset.html !== list) {
      $("compare-list").innerHTML = list;
      $("compare-list").dataset.html = list;
    }
    const tabsEl = $("tabs");
    const tabsHtml = TABS.map(([id, label]) =>
      `<a href="#tab=${esc(id)}" data-act="tab" data-tab="${esc(id)}"${id === S.tab ? ' aria-current="page"' : ""}>${esc(label)}</a>`)
      .join("");
    if (tabsEl.dataset.html !== tabsHtml) {
      tabsEl.innerHTML = tabsHtml;
      tabsEl.dataset.html = tabsHtml;
    }
    const auto = $("auto");
    const activeRun = S.snap[S.run]?.run || S.runs.find((run) => run.id === S.run);
    const liveRun = activeRun?.status === "running";
    auto.hidden = $("refresh").hidden = Boolean(BUNDLE);
    auto.setAttribute("aria-pressed", String(S.auto));
    auto.dataset.state = !S.auto ? "paused" : liveRun ? "live" : "auto";
    auto.textContent = !S.auto ? "Paused" : liveRun ? txt`Live \u00b7 ${REFRESH_S}s` : txt`Auto \u00b7 ${REFRESH_S}s`;
    auto.title = S.auto ? "Pause automatic refresh" : "Resume automatic refresh and fetch latest snapshot";
    for (const pill of $("page").querySelectorAll(".auto-toggle")) {
      pill.className = txt`badge auto-toggle ${S.auto ? "live" : "paused"}`;
      pill.setAttribute("aria-pressed", String(S.auto));
      pill.textContent = S.auto ? "Live" : "Paused";
      pill.title = auto.title;
    }
    let fresh = "";
    if (BUNDLE) fresh = txt`offline export \u00b7 ${new Date(BUNDLE.exported_at * 1000).toLocaleString("en-GB")}`;
    else if (S.lastOk) {
      fresh = txt`snapshot ${clock(S.lastOk)}` + (!S.auto ? " \u00b7 paused" : document.hidden ? " \u00b7 paused"
        : S.pendingRender ? " \u00b7 selecting" : txt` \u00b7 next ${S.countdown} s`);
    }
    $("fresh").textContent = fresh;
    const theme = document.documentElement.dataset.theme || "auto";
    $("theme").textContent = txt`Theme: ${theme}`;
    $("alert").hidden = !S.error;
    $("alert").textContent = S.error ? txt`The viewer could not refresh: ${S.error}` : "";
    $("foot").textContent = S.runs.length ? txt`${S.runs.length} run(s) \u00b7 nothing is ever written to them` : "";
  }

  // ----- render -----

  function captureFocus(page) {
    const active = document.activeElement;
    if (!active || !page.contains?.(active)) return null;
    if (active.id !== "metric-filter" && !active.dataset?.f) return null;
    return { id: active.id || "", f: active.dataset?.f || "", start: active.selectionStart, end: active.selectionEnd };
  }

  function restoreFocus(page, focusSaved) {
    if (!focusSaved) return;
    const again = focusSaved.id ? $(focusSaved.id) : page.querySelector?.(txt`[data-f="${focusSaved.f}"]`);
    if (!again) return;
    again.focus?.();
    if (typeof focusSaved.start === "number" && typeof focusSaved.end === "number") {
      again.setSelectionRange?.(focusSaved.start, focusSaved.end);
    }
  }

  function render(fromAuto = false) {
    if (fromAuto && isSelectingText()) {
      S.pendingRender = true;
      chrome();
      return;
    }
    S.pendingRender = false;
    chrome();
    const page = $("page");
    const snap = S.snap[S.run];
    if (S.view && S.view.run === S.run) {
      for (const node of page.querySelectorAll("details[data-k]")) {
        if (node.dataset.k !== "explorer") S.details[detailKey(node.dataset.k)] = Boolean(node.open);
      }
    }
    if (S.runs.length && snap) {
      if (S.tab === "trajectories" && patchTrajectories(page, snap, fromAuto)) {
        writeUrl();
        return;
      }
      if (S.tab === "audit" && patchAudit(page, snap, fromAuto)) {
        writeUrl();
        return;
      }
    }
    const focus = captureFocus(page);
    const winX = window.scrollX || 0, winY = window.scrollY || 0;
    const scroll = {};
    if (S.view && S.view.run === S.run && S.view.tab === S.tab) {
      for (const node of page.querySelectorAll("[data-scroll]")) scroll[node.dataset.scroll] = [node.scrollLeft, node.scrollTop];
    }
    S.charts = bare();
    S.panels = bare();
    let html = "";
    if (!S.runs.length) {
      html = `<div class="empty"><h3>No run here yet</h3><p>A run directory holds <code>run.json</code> and ` +
        `the JSONL files <code>RunWriter</code> appends to. Point <code>mint-obs --runs-dir</code> at one, or at a ` +
        `directory of them, or try <code>mint-obs --demo</code>.</p></div>`;
      S.view = null;
    } else if (!snap) {
      html = `<div class="empty">Reading ${esc(S.run)}\u2026</div>`;
      S.view = null;
    } else {
      html = S.tab === "trajectories" ? trajectories(snap) : S.tab === "audit" ? audit(snap)
        : S.tab === "timeline" ? timelineTab(snap) : overview(snap);
    }
    if (fromAuto && S.view && S.view.tab === S.tab && S.view.run === S.run && S.view.html === html) {
      writeUrl();
      return;
    }
    page.innerHTML = html;
    if (S.runs.length && snap && S.tab !== "trajectories" && S.tab !== "audit") {
      S.view = { tab: S.tab, run: S.run, html };
    }
    for (const node of page.querySelectorAll("details[data-k]")) {
      if (node.dataset.k === "explorer") continue;  // drawn open or closed from S.explorer
      const storedOpen = own(S.details, detailKey(node.dataset.k));
      if (storedOpen !== undefined) node.open = Boolean(storedOpen);
    }
    for (const node of page.querySelectorAll("[data-scroll]")) {
      const at = scroll[node.dataset.scroll];
      if (at) [node.scrollLeft, node.scrollTop] = at;
      else if (node.dataset.scroll === "steps") node.scrollLeft = node.scrollWidth;
    }
    if (fromAuto) window.scrollTo?.(winX, winY);
    else {
      page.querySelector(".tlist [aria-current='true']")?.scrollIntoView?.({ block: "nearest" });
      if (!scroll.cols) page.querySelector(".traj.sel")?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
    }
    restoreFocus(page, focus);
    writeUrl();
  }

  const focusStep = (snap) => S.step != null && snap.steps.some((s) => s.step === S.step) ? S.step
    : snap.steps.length ? snap.steps[snap.steps.length - 1].step : null;

  // ----- overview: what the run is doing, in six cards and six panels -----

  const fmt = (v, unit) => unit === "pct" ? pct(v) : unit === "secs" ? secs(v) : unit === "tokens" ? compact(v) : num(v, 4);
  const signed = (v, unit) => `${v > 0 ? "\u25b2 +" : v < 0 ? "\u25bc \u2212" : "\u00b1"}${unit === "pct"
    ? `${(Math.abs(v) * 100).toFixed(1)} pt` : fmt(Math.abs(v), unit)}`;
  const level = (v) => v === "error" ? "error" : v === "warn" ? "warn" : "";
  const tone = (v) => isNum(v) ? Math.min(Math.max(Math.round(v), 0), SLOTS) : 0;
  const pts = (v) => arr(v).filter((p) => Array.isArray(p) && isNum(p[0]) && isNum(p[1]));
  const clip = (text, n) => String(text).length > n ? txt`${String(text).slice(0, n - 1)}\u2026` : String(text);
  const tabLabel = (id) => (TABS.find(([tab]) => tab === id) || [])[1] || "Overview";

  function overview(snap) {
    const ov = isObj(snap.overview) ? snap.overview : {};
    const ctx = overviewContext(ov);
    const panels = arr(ov.panels).filter(isObj).map((panel) => panelBox(panel, ctx)).join("");
    return runHead(snap) + overviewBar(snap, ctx) + diagnostics(snap, ov) + kpiCards(ov) +
      `<div class="panels">${panels}</div>` + pinned() + explorer(snap) + checkpoints(snap, ov);
  }

  function runHead(snap) {
    const { run, kpis: k } = snap;
    const meta = [["model", run.model], ["rank", run.rank], ["mode", run.mode], ["recipe", run.recipe],
      ["tags", Array.isArray(run.tags) ? run.tags.join(", ") : run.tags], ["started", run.started_at],
      ["ended", run.ended_at]].filter(([, value]) => value != null && value !== "")
      .map(([key, value]) => `<span><b>${esc(key)}</b> ${esc(value)}</span>`).join("");
    const session = run.session_id ? `<span><b>session</b> <span class="mono">${esc(run.session_id)}</span>` +
      `${copyButton(run.session_id)}</span>` : "";
    const tokens = k.generated_tokens ?? k.total_tokens;
    const facts = `<span><b>step</b> ${esc(k.step ?? "\u2013")}${k.total_steps ? ` / ${esc(k.total_steps)}` : ""}` +
      `${k.progress != null ? ` (${pct(k.progress)})` : ""}</span>` +
      (k.rollouts ? `<span><b>rollouts</b> ${num(k.valid_rollouts)} valid / ${num(k.rollouts)} \u00b7 ${esc(k.infra_failure)} infra ` +
        `\u00b7 ${esc(k.no_verdict)} no verdict</span>` : "") +
      (tokens != null ? `<span><b>${k.generated_tokens != null ? "sampled tokens" : "tokens"}</b> ${compact(tokens)}</span>` : "") +
      (k.policy_version != null ? `<span><b>policy</b> v${esc(k.policy_version)}</span>` : "");
    const liveToggle = !BUNDLE && run.status === "running"
      ? `<button class="badge auto-toggle ${S.auto ? "live" : "paused"}" data-act="auto" aria-pressed="${S.auto ? "true" : "false"}" ` +
        `title="${S.auto ? "Pause automatic refresh" : "Resume automatic refresh and fetch latest snapshot"}">${S.auto ? "Live" : "Paused"}</button>`
      : "";
    return `<div class="runhead"><h1>${esc(run.id)}</h1>${statusBadge(run.status, run.status_detail)}${liveToggle}` +
      `${copyButton(run.id, "copy run id")}</div><div class="meta">${facts}${meta}${session}</div>` +
      (run.error ? `<div id="run-error" class="break">${esc(run.error)}</div>` : "");
  }

  // What the six panels share: the runs overlaid on them, and one step axis.
  function overviewContext(ov) {
    const ids = S.cmp.filter((id) => isObj(own(S.snap, id)?.overview));
    const all = new Set(arr(ov.steps).filter(isNum));
    for (const id of ids) for (const step of arr(S.snap[id].overview.steps).filter(isNum)) all.add(step);
    const steps = [...all].sort((a, b) => a - b);
    return { ids, steps, x0: (steps[0] ?? 0) - 0.5, x1: (steps.at(-1) ?? 0) + 0.5 };
  }

  const dashSwatch = (at) => `<svg class="dash" viewBox="0 0 26 8" aria-hidden="true"><line x1="1" x2="25" y1="4" y2="4"` +
    `${at < 0 ? "" : ` stroke-dasharray="${esc(DASHES[at % DASHES.length])}"`}/></svg>`;

  function overviewBar(snap, ctx) {
    const others = S.runs.filter((run) => run.id !== S.run);
    const boxes = others.slice(0, CMP_SHOWN).map((run) => `<label><input type="checkbox" data-cmp="${esc(run.id)}"` +
      `${S.cmp.includes(run.id) ? " checked" : ""} />${dashSwatch(S.cmp.indexOf(run.id))}<span class="mono">${esc(run.id)}</span></label>`).join("");
    const compare = others.length ? `<span class="cmpset"><span class="k">Overlay</span>${boxes}` +
      `${others.length > CMP_SHOWN ? `<span class="small">+${others.length - CMP_SHOWN} in Compare</span>` : ""}</span>` : "";
    const latest = ctx.steps.length ? ctx.steps[ctx.steps.length - 1] : null;
    const locked = S.step != null;
    const at = locked ? S.step : latest;
    const jump = at == null ? "" : ["trajectories", "audit", "timeline"].map((tab) =>
      `<button class="btn mini" data-act="goto" data-tab="${esc(tab)}" data-step="${esc(at)}">${esc(tabLabel(tab))} \u2192</button>`).join("");
    return `<div class="ovbar">${compare}<button class="btn mini" data-act="ema" aria-pressed="${S.ema ? "true" : "false"}" ` +
      `title="Draw the exponential moving average; the logged points stay as a faint line">EMA smoothing</button>` +
      `<div class="grow"></div><span class="lockbox${locked ? " on" : ""}">` +
      `${at == null ? `<span class="small">no step logged yet</span>` : locked ? `<b>Step ${esc(at)}</b> locked`
        : `<span class="small">latest</span> <b>step ${esc(at)}</b>`}` +
      `${jump}${locked ? `<button class="btn mini" data-act="latest">Unlock</button>` : ""}</span></div>`;
  }

  function diagnostics(snap, ov) {
    const health = arr(ov.health).filter(isObj).filter((item) => item.value != null).map((item) =>
      `<span class="${level(item.level)}">${esc(item.label)} <b>${fmt(item.value, item.unit)}</b></span>`).join("");
    const found = arr(snap.diagnostics).filter(isObj);
    if (!found.length) {
      return `<div class="diag-ok"><i class="lamp ok"></i><b>No rule fired</b>${health}` +
        `<span class="small">zero-variance groups, truncation, KL / mismatch / MIS, infrastructure failures, TITO breaks</span></div>`;
    }
    const worst = found.some((d) => d.severity === "error") ? "error" : found.some((d) => d.severity === "warn") ? "warn" : "info";
    const items = found.map((d, at) => {
      const target = isObj(d.drill) ? d.drill : null;
      const chips = arr(d.steps).map((step) => `<button class="chip" data-act="step" data-step="${esc(step)}" title="Lock this step">S${esc(step)}</button>`).join("");
      return `<div class="diag ${level(d.severity)}"><div class="diag-top"><span class="badge ${esc(d.severity)}">${esc(d.severity)}</span>` +
        `<b>${esc(d.title)}</b><span class="grow"></span>` +
        `${target ? `<button class="btn mini" data-act="drill" data-d="${esc(at)}">${esc(tabLabel(target.tab))} \u00b7 step ${esc(target.step)} \u2192</button>` : ""}</div>` +
        `<div class="muted" title="${esc(d.detail)}">${esc(d.detail)}</div><div class="steps">${chips}` +
        `${d.num_steps > arr(d.steps).length ? `<span class="small">+${d.num_steps - arr(d.steps).length}</span>` : ""}` +
        `${d.metric ? `<button class="copy" data-act="metric" data-metric="${esc(d.metric)}">chart ${esc(d.metric)}</button>` : ""}</div></div>`;
    }).join("");
    return `<div class="diag-ok"><i class="lamp ${esc(worst)}"></i><b>${esc(found.length)} finding(s)</b>${health}</div>` +
      `<div class="diags">${items}</div>`;
  }

  function kpiCards(ov) {
    return `<div class="cards">${arr(ov.kpis).filter(isObj).map((card) => {
      const facets = arr(card.subs).filter(isObj).map((sub) =>
        `<span class="${level(sub.level)}">${esc(sub.label)} <b>${fmt(sub.value, sub.unit)}</b></span>`).join("");
      const since = isNum(card.delta) && card.delta_from != null;
      return `<div class="card ${level(card.level)}"><div class="clabel"><span>${esc(card.label)}</span>` +
        `${card.badge ? `<span class="badge info">${esc(card.badge)}</span>` : ""}<span class="grow"></span>` +
        `${card.step != null ? `<span class="csub">${since ? `step ${esc(card.delta_from)} \u2192 ` : "step "}${esc(card.step)}</span>` : ""}</div>` +
        `<div class="cnum">${fmt(card.value, card.unit)}` +
        `${since ? `<em class="${card.delta > 0 ? "up" : card.delta < 0 ? "down" : ""}">${signed(card.delta, card.unit)}</em>` : ""}</div>` +
        `${facets ? `<div class="csubs">${facets}</div>` : ""}${card.note ? `<div class="cnote">${esc(card.note)}</div>` : ""}</div>`;
    }).join("")}</div>`;
  }

  // ----- overview: one panel -----

  const secPer = (hi) => hi >= 7200 ? 3600 : hi >= 120 ? 60 : 1;
  const snapZero = (v, step) => Math.abs(v) < step * 1e-9 ? 0 : Number(v.toPrecision(12));

  function tickStep(lo, hi, count) {
    const span = hi - lo || Math.abs(hi) || 1;
    const raw = span / count, pow = 10 ** Math.floor(Math.log10(raw));
    return [1, 2, 2.5, 5, 10].map((m) => m * pow).find((m) => m >= raw) || 10 * pow;
  }

  function yScale(axis, values) {
    const fixedLo = isNum(axis.min), fixedHi = isNum(axis.max);
    let lo = Math.min(fixedLo ? axis.min : Infinity, ...values);
    let hi = Math.max(fixedHi ? axis.max : -Infinity, ...values);
    if (!Number.isFinite(lo)) lo = 0;
    if (!Number.isFinite(hi)) hi = lo + 1;
    const rawLo = lo, rawHi = hi;
    const mag = Math.max(Math.abs(lo), Math.abs(hi));
    if (hi <= lo || (mag > 0 && hi - lo <= 1e-9 * mag)) {
      const pad = Math.abs(lo) * 0.1 || 0.5;
      [lo, hi] = [fixedLo && lo <= axis.min ? lo : lo - pad, hi + pad];
    }
    let per = axis.unit !== "secs" ? 1 : secPer(hi);
    let step = tickStep(lo / per, hi / per, 4) * per;
    lo = snapZero(Math.floor(lo / step + 1e-9) * step, step);
    hi = snapZero(Math.ceil(hi / step - 1e-9) * step, step);
    if (axis.unit === "secs" && secPer(hi) !== per) {
      per = secPer(hi);
      step = tickStep(rawLo / per, Math.max(rawHi, hi) / per, 4) * per;
      lo = snapZero(Math.floor(rawLo / step + 1e-9) * step, step);
      hi = snapZero(Math.ceil(rawHi / step - 1e-9) * step, step);
    }
    if (lo > rawLo) lo = snapZero(lo - step, step);
    if (hi < rawHi) hi = snapZero(hi + step, step);
    if (!(hi > lo) || !Number.isFinite(hi - lo)) {
      const bump = Math.max(step, Math.abs(rawLo) * 1e-6, 1e-9);
      lo = rawLo - bump;
      hi = rawHi + bump;
      step = (hi - lo) / 4;
    }
    const count = Math.round((hi - lo) / step);
    const stops = count >= 1 && count <= 10
      ? Array.from({ length: count + 1 }, (_, i) => snapZero(lo + i * step, step))
      : ticksOf(lo, hi, axis.unit, per);
    const span = hi - lo;
    const Y = (v) => {
      const t = Math.min(Math.max((v - lo) / span, 0), 1);
      return PT + (1 - t) * (PH - PT - PB);
    };
    return { lo, hi, per, ticks: stops, Y };
  }

  // Where an axis draws its lines. Seconds are cut in whole minutes or hours once they are read as such.
  function ticksOf(lo, hi, unit, per = unit !== "secs" ? 1 : secPer(hi)) {
    const step = tickStep(lo / per, hi / per, 4) * per;
    return ticksFor(lo / per, hi / per, 4).map((v) => snapZero(v * per, step));
  }
  const tickLabel = (v, unit, per = 1, prec = 3) => unit === "pct"
    ? (prec > 3 ? txt`${Number((v * 100).toPrecision(prec))}%` : txt`${Math.round(v * 100)}%`)
    : unit !== "secs" ? axisLabel(v, prec)
    : per === 3600 ? txt`${axisLabel(v / 3600, prec)}h` : per === 60 ? txt`${axisLabel(v / 60, prec)}m` : txt`${axisLabel(v, prec)}s`;
  function tickLabels(stops, unit, per = 1) {
    for (let prec = 3; prec <= 13; prec += 1) {
      const out = stops.map((v) => tickLabel(v, unit, per, prec));
      if (new Set(out).size === out.length) return out;
    }
    return stops.map((v) => tickLabel(v, unit, per, 14));
  }

  function panelBox(panel, ctx) {
    const series = arr(panel.series).filter(isObj);
    const others = !panel.compare ? [] : ctx.ids.map((id, at) => ({
      id, at, panel: arr(S.snap[id].overview.panels).find((other) => isObj(other) && other.key === panel.key),
    })).filter((other) => isObj(other.panel));
    const twoAxes = isObj(panel.axes) && isObj(panel.axes.right);
    const legend = series.map((line) => `<span><i class="c${tone(line.color)}"></i>${esc(line.label)}` +
      `${twoAxes && line.axis === "right" ? `<span class="k"> \u2192</span>` : ""}</span>`).join("");
    const badges = arr(panel.badges).map((badge) => `<span class="badge info">${esc(badge)}</span>`).join("");
    const head = `<div class="phead"><h3>${esc(panel.title)}</h3>${badges}` +
      `${panel.kind === "bars" ? "" : `<div class="legend">${legend}</div>`}</div>`;  // a bar carries its own label
    const note = panel.note ? `<div class="pnote">${esc(panel.note)}</div>` : "";
    if (panel.empty || !series.length || !ctx.steps.length) {
      return `<section class="panel">${head}<div class="pempty">${esc(panel.empty || "Nothing was logged for this panel yet.")}</div></section>`;
    }
    const figure = panel.kind === "bars" ? barsSvg(panel, series, others) : plotSvg(panel, series, others, ctx);
    return `<section class="panel">${head}${figure}${note}</section>`;
  }

  // Per-step stacked bar totals and per-series y values for plotSvg's scale.
  function stackTotals(series) {
    const sums = new Map();
    for (const line of series) {
      for (const [step, value] of pts(line.points)) {
        if (value > 0) sums.set(step, (sums.get(step) || 0) + value);
      }
    }
    return [...sums.values()];
  }

  function lineValues(line) {
    const raw = pts(line.points), smooth = pts(line.smooth);
    const shown = S.ema && raw.length > 2 && smooth.length === raw.length ? [...raw, ...smooth] : raw;
    return shown.map((p) => p[1]);
  }

  // Lines on one or two value axes, or one stacked bar per step. The x axis is the step, shared by every panel.
  function plotSvg(panel, series, others, ctx) {
    const stacked = panel.kind === "stack";
    const axes = isObj(panel.axes) ? panel.axes : {};
    const right = (line) => isObj(line) && line.axis === "right";
    const refs = arr(panel.refs).filter((ref) => isObj(ref) && isNum(ref.value));
    // One rule says which axis a line is on, for the scale and for the drawing alike: this run's panel
    // decides. A line overlaid from another run goes where this run's series of the same key is, and a
    // panel without a right axis has everything on the left, whatever the other run's panel says.
    const hasRight = isObj(axes.right);
    const twinOf = (line) => series.find((mine) => mine.key === line.key) || line;
    const onRight = (line) => hasRight && right(twinOf(line));
    const valuesOn = (side) => stacked ? (side ? [] : stackTotals(series)) : [
      ...series.filter((line) => onRight(line) === side).flatMap(lineValues),
      ...others.flatMap((other) => arr(other.panel.series).filter((line) => isObj(line) && onRight(line) === side)
        .flatMap(lineValues)),
      ...refs.filter((ref) => (hasRight && right(ref)) === side).map((ref) => ref.value)];
    const leftScale = yScale(isObj(axes.left) ? axes.left : {}, valuesOn(false));
    const rightScale = hasRight ? yScale(axes.right, valuesOn(true)) : null;
    const scaleOf = (line) => onRight(line) ? rightScale : leftScale;
    const X = (v) => PL + (v - ctx.x0) / (ctx.x1 - ctx.x0) * (PW - PL - PR);
    const path = (points, Y) => points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
    const leftUnit = isObj(axes.left) ? axes.left.unit : "num";
    const leftLabels = tickLabels(leftScale.ticks, leftUnit, leftScale.per);
    const rightLabels = rightScale ? tickLabels(rightScale.ticks, axes.right.unit, rightScale.per) : [];
    const grid = leftScale.ticks.map((v, i) =>
      `<line class="pgrid" x1="${PL}" x2="${PW - PR}" y1="${leftScale.Y(v).toFixed(1)}" y2="${leftScale.Y(v).toFixed(1)}"/>` +
      `<text class="paxis" x="${PL - 6}" y="${(leftScale.Y(v) + 3.5).toFixed(1)}" text-anchor="end">${esc(leftLabels[i])}</text>`).join("") +
      (rightScale ? rightScale.ticks.map((v, i) =>
        `<text class="paxis" x="${PW - PR + 6}" y="${(rightScale.Y(v) + 3.5).toFixed(1)}">${esc(rightLabels[i])}</text>`).join("") : "");
    const first = ctx.steps[0], last = ctx.steps[ctx.steps.length - 1];
    const ticked = ctx.steps.length <= 8 ? ctx.steps
      : ticksFor(first, last, 7).filter((v) => Number.isInteger(v) && v >= first && v <= last);
    const stepAxis = ticked.map((v) => `<text class="paxis" x="${X(v).toFixed(1)}" y="${PH - 7}" text-anchor="middle">${esc(v)}</text>`).join("") +
      `<line class="pgrid base" x1="${PL}" x2="${PW - PR}" y1="${PH - PB}" y2="${PH - PB}"/>`;
    const marks = [];
    if (stacked) {
      const own = [...new Set(series.flatMap((line) => pts(line.points).map((p) => p[0])))].sort((a, b) => a - b);
      const gap = own.slice(1).reduce((least, step, i) => Math.min(least, step - own[i]), Infinity);
      const width = Math.max(1, Math.min(34, (PW - PL - PR) * (Number.isFinite(gap) ? gap : 1) / (ctx.x1 - ctx.x0) * 0.74));
      const lookups = series.map((line) => new Map(pts(line.points)));
      for (const step of own) {
        let base = 0;
        series.forEach((line, at) => {
          const value = lookups[at].get(step);
          if (!isNum(value) || value <= 0) return;
          const top = leftScale.Y(base + value), bottom = leftScale.Y(base);
          marks.push(`<rect class="pfill c${tone(line.color)}" x="${(X(step) - width / 2).toFixed(1)}" y="${top.toFixed(1)}" ` +
            `width="${width.toFixed(1)}" height="${Math.max(bottom - top, 0).toFixed(1)}"/>`);
          base += value;
        });
      }
    } else {
      for (const other of others) {
        for (const line of arr(other.panel.series).filter(isObj)) {
          const twin = twinOf(line), raw = pts(line.points), smooth = pts(line.smooth);
          const shown = S.ema && raw.length > 2 && smooth.length === raw.length ? smooth : raw, Y = scaleOf(line).Y;
          if (shown.length === 1) {
            marks.push(`<circle class="pring c${tone(twin.color)}" cx="${X(shown[0][0]).toFixed(1)}" cy="${Y(shown[0][1]).toFixed(1)}" r="4.5"/>`);
          } else if (shown.length) {
            marks.push(`<path class="pline cmp c${tone(twin.color)}" stroke-dasharray="${esc(DASHES[other.at % DASHES.length])}" d="${path(shown, Y)}"/>`);
          }
        }
      }
      series.forEach((line, at) => {
        const raw = pts(line.points), smooth = pts(line.smooth), Y = scaleOf(line).Y;
        const smoothed = S.ema && raw.length > 2 && smooth.length === raw.length;
        if (raw.length === 1) {  // one point is a dot with its value written next to it, never an empty canvas
          const x = X(raw[0][0]), y = Y(raw[0][1]);
          const ty = y < PT + 14 ? y + 16 : y > PH - PB - 20 ? y - 9 : y + (at % 2 ? 17 : -9);
          marks.push(`<circle class="pdot c${tone(line.color)}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5"/>` +
            `<text class="pval" x="${x.toFixed(1)}" y="${ty.toFixed(1)}" text-anchor="middle">${fmt(raw[0][1], line.unit)}</text>`);
          return;
        }
        if (smoothed) marks.push(`<path class="pline faint c${tone(line.color)}" d="${path(raw, Y)}"/>`);
        marks.push(`<path class="pline c${tone(line.color)}" d="${path(smoothed ? smooth : raw, Y)}"/>`);
        if (raw.length <= 16) {
          marks.push(raw.map((p) => `<circle class="pmark c${tone(line.color)}" cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="2.4"/>`).join(""));
        }
      });
    }
    const limits = refs.map((ref) => {
      const y = (hasRight && right(ref) ? rightScale : leftScale).Y(ref.value);
      return `<line class="pref ${level(ref.level)}" x1="${PL}" x2="${PW - PR}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}"/>` +
        `<text class="preflabel ${level(ref.level)}" x="${PW - PR - 4}" y="${(y - 3).toFixed(1)}" text-anchor="end">${esc(ref.label)}</text>`;
    }).join("");
    S.panels[String(panel.key)] = { panel, series, others, ctx, scaleOf };
    return `<svg viewBox="0 0 ${PW} ${PH}" data-panel="${esc(panel.key)}" role="img" ` +
      `aria-label="${esc(panel.title)} by step">${grid}${stepAxis}${limits}${marks.join("")}<g class="hover"></g></svg>`;
  }

  // The point of another run's series with the same key: at `step` when it has one, else its newest.
  const twinPoint = (other, line, step) => {
    const twin = arr(other.panel.series).find((candidate) => isObj(candidate) && candidate.key === line.key);
    const points = twin ? pts(twin.points) : [];
    return points.find((p) => p[0] === step) || points.at(-1) || null;
  };

  // One evaluation: a bar per series, written out, in place of lines that would hold a single point each.
  function barsSvg(panel, series, others) {
    const axis = isObj(panel.axes) && isObj(panel.axes.left) ? panel.axes.left : {};
    const rows = series.map((line) => ({ line, point: pts(line.points).at(-1) })).filter((row) => row.point);
    if (!rows.length) return `<div class="pempty">Nothing was logged for this panel yet.</div>`;
    const step = rows[0].point[0];
    const values = [...rows.map((row) => row.point[1]), ...others.flatMap((other) => rows.map((row) => twinPoint(other, row.line, step))
      .filter(Boolean).map((p) => p[1]))];
    const lo = Math.min(0, ...values), hi = Math.max(isNum(axis.max) ? axis.max : 0, ...values, lo + 1e-9);
    const X = (v) => BAR_LABELS + (v - lo) / (hi - lo) * (PW - BAR_LABELS - PR);
    const band = Math.min(40, (PH - PT - PB) / rows.length), thick = band * (others.length ? 0.4 : 0.6);
    const bars = rows.map((row, at) => {
      const top = PT + at * band + (band - thick * (others.length ? 2 : 1)) / 2, value = row.point[1];
      const twins = others.map((other) => ({ other, point: twinPoint(other, row.line, step) })).filter((twin) => twin.point).slice(0, 1);
      const rival = twins.map((twin) => `<rect class="pfill cmp c${tone(row.line.color)}" x="${X(Math.min(twin.point[1], 0)).toFixed(1)}" ` +
        `y="${(top + thick).toFixed(1)}" width="${Math.max(Math.abs(X(twin.point[1]) - X(0)), 1).toFixed(1)}" height="${thick.toFixed(1)}" ` +
        `data-tip="${esc(txt`${row.line.label}\n${twin.other.id} \u00b7 step ${twin.point[0]}: ${fmt(twin.point[1], row.line.unit)}`)}"/>` +
        `<text class="pval dim" x="${(X(Math.max(twin.point[1], 0)) + 6).toFixed(1)}" y="${(top + thick * 1.5 + 4).toFixed(1)}">${fmt(twin.point[1], row.line.unit)}</text>`).join("");
      return `<text class="plabel" x="${BAR_LABELS - 8}" y="${(top + thick / 2 + 4).toFixed(1)}" text-anchor="end">${esc(clip(row.line.label, 20))}</text>` +
        `<rect class="pfill c${tone(row.line.color)}" x="${X(Math.min(value, 0)).toFixed(1)}" y="${top.toFixed(1)}" ` +
        `width="${Math.max(Math.abs(X(value) - X(0)), 1).toFixed(1)}" height="${thick.toFixed(1)}" ` +
        `data-tip="${esc(txt`${row.line.label}\nstep ${row.point[0]}: ${fmt(value, row.line.unit)}`)}"/>` +
        `<text class="pval" x="${(X(Math.max(value, 0)) + 6).toFixed(1)}" y="${(top + thick / 2 + 4).toFixed(1)}">${fmt(value, row.line.unit)}</text>${rival}`;
    }).join("");
    const barPer = axis.unit !== "secs" ? 1 : secPer(hi);
    const barTicks = ticksOf(lo, hi, axis.unit, barPer);
    const barLabels = tickLabels(barTicks, axis.unit, barPer);
    const scale = barTicks.map((v, i) => `<line class="pgrid" x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="${PT}" y2="${PH - PB}"/>` +
      `<text class="paxis" x="${X(v).toFixed(1)}" y="${PH - 7}" text-anchor="middle">${esc(barLabels[i])}</text>`).join("");
    S.panels[String(panel.key)] = { panel, series, others, bars: true };
    return `<svg viewBox="0 0 ${PW} ${PH}" data-panel="${esc(panel.key)}" data-step="${esc(step)}" role="img" ` +
      `aria-label="${esc(panel.title)} at step ${esc(step)}">${scale}${bars}</svg>`;
  }

  function stepUnder(svg, event) {
    if (svg.dataset.step != null && svg.dataset.step !== "") return Number(svg.dataset.step);
    const model = S.panels[svg.dataset.panel];
    if (!model || !model.ctx || !model.ctx.steps.length) return null;
    const box = svg.getBoundingClientRect();
    const x = (event.clientX - box.left) / (box.width || 1) * PW;
    const value = model.ctx.x0 + (x - PL) / (PW - PL - PR) * (model.ctx.x1 - model.ctx.x0);
    return model.ctx.steps.reduce((best, step) => Math.abs(step - value) < Math.abs(best - value) ? step : best, model.ctx.steps[0]);
  }

  // The crosshair of one panel at `step`: every panel gets one while the pointer is over any of them.
  function crosshair(svg, step) {
    const model = S.panels[svg.dataset.panel], hover = svg.querySelector(".hover");
    if (!hover) return;
    if (!model || model.bars || step == null) { hover.innerHTML = ""; return; }
    const x = PL + (step - model.ctx.x0) / (model.ctx.x1 - model.ctx.x0) * (PW - PL - PR);
    const dots = model.panel.kind === "stack" ? "" : model.series.map((line) => {
      const point = pts(line.points).find((p) => p[0] === step);
      return point ? `<circle class="pdot c${tone(line.color)}" cx="${x.toFixed(1)}" cy="${model.scaleOf(line).Y(point[1]).toFixed(1)}" r="4"/>` : "";
    }).join("");
    hover.innerHTML = `<line class="cross" x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${PT}" y2="${PH - PB}"/>${dots}`;
  }

  function panelTip(svg, step) {
    const model = S.panels[svg.dataset.panel];
    if (!model || step == null) return null;
    const at = (points) => pts(points).find((p) => p[0] === step);
    const rowsOf = model.series.map((line) => {
      const point = at(line.points), count = at(line.counts);
      const overlaid = model.others.map((other) => {
        const twin = arr(other.panel.series).find((candidate) => isObj(candidate) && candidate.key === line.key);
        const found = twin ? at(twin.points) : null;
        return found ? `\n    <span class="k">${esc(other.id)}</span>  <b>${fmt(found[1], line.unit)}</b>` : "";
      }).join("");
      return point || overlaid ? `<i class="sw c${tone(line.color)}"></i> ${esc(line.label)}  <b>${point ? fmt(point[1], line.unit) : "\u2013"}</b>` +
        `${count ? ` <span class="k">(${num(count[1])})</span>` : ""}${overlaid}` : "";
    }).filter(Boolean).join("\n");
    const asides = arr(model.panel.tips).filter(isObj).map((tip) => {
      const point = at(tip.points);
      return point ? `<span class="k">${esc(tip.label)}</span>  ${fmt(point[1], tip.unit)}` : "";
    }).filter(Boolean).join("\n");
    return `<b>${esc(model.panel.title)}</b>  <span class="k">step</span> ${esc(step)}\n` +
      `${rowsOf ? rowsOf : `<span class="k">nothing logged at this step</span>`}${asides ? `\n${asides}` : ""}`;
  }

  // ----- overview: pinned metrics, the metric explorer -----

  function loadPins() {
    try {
      const stored = JSON.parse(localStorage.getItem(PIN_KEY) || "[]");
      return [...new Set(arr(stored).filter((name) => typeof name === "string"))].slice(0, PIN_LIMIT);
    } catch (error) { return []; }  // no storage (a sandboxed report) or not JSON: start without pins
  }

  function savePins() {
    try {
      localStorage.setItem(PIN_KEY, JSON.stringify(S.pins));
    } catch (error) { /* the pins still hold for this page */ }
  }

  const pinButton = (name) => `<button class="pin" data-act="pin" data-metric="${esc(name)}" aria-pressed="${S.pins.includes(name) ? "true" : "false"}" ` +
    `title="${S.pins.includes(name) ? "Unpin" : "Pin under the panels"}">\u2605</button>`;
  const metricLines = (name) => watched().filter((id) => S.snap[id]).map((id) => ({ id, color: colorOf(id),
    points: pts(own(S.snap[id].metrics?.series, name)) })).filter((line) => line.points.length);
  const runLegend = () => watched().filter((id) => S.snap[id]).length > 1 ? `<div class="legend">${watched().filter((id) => S.snap[id])
    .map((id) => `<span><i style="background:${colorOf(id)}"></i><span class="mono">${esc(id)}</span></span>`).join("")}</div>` : "";

  function pinned() {
    if (!S.pins.length) return "";
    const charts = S.pins.map((name) => {
      const lines = metricLines(name);
      return lines.length ? chart(name, lines) : `<div class="chart"><div class="name" title="${esc(name)}">${pinButton(name)}` +
        `<span>${esc(name)}</span></div><div class="small">not logged by this run</div></div>`;
    }).join("");
    return `<div class="head"><h2>Pinned metrics</h2><span class="note">kept in this browser \u00b7 \u2605 unpins</span>` +
      `<div class="grow"></div>${runLegend()}</div><div class="charts">${charts}</div>`;
  }

  function explorer(snap) {
    const count = Object.keys(snap.metrics.series).length;
    return `<details class="explorer" data-k="explorer"${S.explorer ? " open" : ""}><summary><span>All metrics</span>` +
      `<span class="count">${esc(count)} series in ${esc(snap.metrics.groups.length)} groups</span>` +
      `<span class="note">every raw metric by group \u00b7 search \u00b7 \u2605 pins a chart under the panels</span></summary>` +
      `${S.explorer ? explorerBody(snap) : ""}</details>`;
  }

  // ----- timeline: steps by wall time, the candidates of one step, the spans of events.jsonl -----

  function timelineTab(snap) {
    const step = focusStep(snap);
    return timeline(snap, step) + matrix(snap, step) + gantt(snap, step);
  }

  function timeline(snap, step) {
    if (!snap.steps.length) {
      return `<div class="head"><h2>Steps</h2></div><div class="empty">No step has been logged yet.</div>`;
    }
    const segments = snap.steps.map((s) => {
      const parts = PHASES.map(([key]) => [key, s.phases[key] || 0]).concat([["other", s.other_s || 0]])
        .filter(([, value]) => isNum(value) && value > 0);
      const band = parts.length ? parts.map(([key, value]) => `<i class="ph-${esc(key)}" style="flex:${value.toFixed(3)}"></i>`).join("")
        : `<i class="ph-other" style="flex:1"></i>`;
      const tip = txt`Step ${s.step}${s.status === "running" ? " (in progress)" : ""}\n` +
        parts.map(([key, value]) => txt`${key}: ${secs(value)}`).join("\n");
      return `<button class="step-segment${s.status === "running" ? " running" : ""}" data-act="step" data-step="${esc(s.step)}" ` +
        `aria-current="${s.step === step}" style="flex-grow:${Math.max(s.total_s, 0.001).toFixed(3)}" data-tip="${esc(tip)}">` +
        `<span class="step-label">S${esc(s.step)}</span><span class="step-band">${band}</span>` +
        `<span class="step-len">${s.total_s ? secs(s.total_s) : "\u2013"}</span></button>`;
    }).join("");
    const s = snap.steps.find((entry) => entry.step === step);
    const extras = Object.entries(s.extra).map(([key, value]) => `<span>${esc(key.replace("timing_s/", ""))} ${secs(value)}</span>`);
    const detail = `<div class="step-detail"><b>Step ${esc(s.step)}${s.status === "running" ? " \u00b7 in progress" : ""}</b>` +
      PHASES.filter(([key]) => s.phases[key] != null).map(([key, label]) =>
        `<span><i class="sw ph-${esc(key)}"></i>${esc(label)} ${secs(s.phases[key])}` +
        `${s.total_s ? ` <span class="muted">${pct(s.phases[key] / s.total_s)}</span>` : ""}</span>`).join("") +
      (s.other_s > 0.05 ? `<span><i class="sw ph-other"></i>Other ${secs(s.other_s)}</span>` : "") +
      `<span><b>total</b> ${secs(s.total_s)}</span>${extras.join("")}` +
      (s.reward_mean != null ? `<span><b>reward</b> ${num(s.reward_mean)}</span>` : "") +
      (s.groups ? `<span>${esc(s.zero_variance_groups)} of ${esc(s.groups)} groups zero-variance</span>` : "") + `</div>`;
    return `<div class="head"><h2>Steps</h2><span class="note">width follows wall time \u00b7 click a step to focus it</span>` +
      `<div class="grow"></div><div class="legend">${PHASES.map(([key, label]) => `<span><i class="ph-${esc(key)}"></i>${esc(label)}</span>`).join("")}` +
      `<span><i class="ph-other"></i>Other</span></div>` +
      (S.step != null ? `<button class="btn mini" data-act="latest">Follow latest</button>` : "") + `</div>` +
      `<div class="step-axis" data-scroll="steps">${segments}</div>${detail}`;
  }

  function matrix(snap, step) {
    const groups = snap.groups.filter((g) => g.step === step);
    const head = `<div class="head"><h2>Candidates \u00b7 step ${esc(step ?? "\u2013")}</h2>` +
      `<span class="note">one row per task, one square per rollout \u00b7 click to open it</span><div class="grow"></div>` +
      `<div class="legend">${["+", "0", "?", "x"].map((kind) => `<span>${cellHtml(kind)}${cellName(kind)}</span>`).join("")}</div></div>`;
    if (!groups.length) {
      return `${head}<div class="empty">${snap.kpis.rollouts ? "No rollout was logged for this step."
        : "This run logged no rollouts (an SFT or DPO run, or a recipe that does not call log_rollout)."}</div>`;
    }
    return `${head}<div class="matrix">${groups.map((g) => `<div class="mrow">` +
      `<button class="task" data-act="group" data-step="${esc(g.step)}" data-task="${esc(g.group_id)}" title="Open this group in Trajectories">` +
      `${esc(g.task_id ?? g.group_id)}${g.zero_variance ? `<span class="zv">zero-var</span>` : ""}</button>` +
      `<span class="cells">${arr(g.cells).map(([i, kind, reward]) => `<button class="cell ${cellClass(kind)}" data-act="open" ` +
        `data-i="${esc(i)}" data-tip="${esc(txt`${cellName(kind)}${reward != null ? txt`\nreward ${num(reward)}` : ""}`)}">` +
        `${esc(kind)}</button>`).join("")}</span>` +
      `<span class="mean">${g.reward_mean != null ? num(g.reward_mean) : "\u2013"}</span></div>`).join("")}</div>`;
  }

  function gantt(snap, step) {
    const ganttTitle = `<h2>Spans</h2><span class="note">events.jsonl spans by lane</span><div class="grow"></div>`;
    const loaded = S.trace[S.run];
    if (!snap.num_events) {
      return `<div class="head">${ganttTitle}</div><div class="empty">This run has no events.jsonl (no TraceRecorder was attached).</div>`;
    }
    if (!loaded) return `<div class="head">${ganttTitle}</div><div class="empty">Reading the timeline\u2026</div>`;
    const all = arr(loaded.trace.traceEvents).filter(isObj);
    const lanes = new Map();
    for (const e of all) if (e.ph === "M" && e.name === "process_name" && isObj(e.args)) lanes.set(e.pid, e.args.name);
    let events = all.filter((e) => e.ph === "X");
    const ofStep = events.filter((e) => e.args && e.args.step === step);
    const whole = S.gantt === "run" || !ofStep.length;
    let t0, t1;
    if (whole) {
      t0 = Math.min(...events.map((e) => e.ts));
      t1 = Math.max(...events.map((e) => e.ts + e.dur));
    } else {
      t0 = Math.min(...ofStep.map((e) => e.ts));
      t1 = Math.max(...ofStep.map((e) => e.ts + e.dur));
      events = events.filter((e) => e.ts < t1 && e.ts + e.dur > t0);
    }
    const span = Math.max(t1 - t0, 1);
    const dropped = Math.max(events.length - GANTT_LIMIT, 0);
    events = events.slice(0, GANTT_LIMIT);
    const rows = new Map();
    for (const e of events) {
      const key = txt`${e.pid}:${e.tid}`;
      if (!rows.has(key)) rows.set(key, { pid: e.pid, tid: e.tid, bars: [] });
      rows.get(key).bars.push(e);
    }
    const ordered = [...rows.values()].sort((a, b) => a.pid - b.pid || a.tid - b.tid);
    const body = ordered.map((row, at) => {
      const lane = lanes.get(row.pid) || "other";
      const bars = row.bars.map((e) => {
        const left = Math.max((e.ts - t0) / span, 0) * 100;
        const width = Math.min((e.ts + e.dur - t0) / span, 1) * 100 - left;
        const args = Object.entries(isObj(e.args) ? e.args : {}).map(([key, value]) => txt`${key}: ${value}`).join("\n");
        const bad = e.args && (e.args.outcome === "infra_failure" || e.args.error);
        return `<i class="g-bar ${esc(lane)}${bad ? " bad" : ""}" style="left:${left.toFixed(3)}%;width:${Math.max(width, 0).toFixed(3)}%" ` +
          `data-tip="${esc(txt`${e.name}\n${secs(e.dur / 1e6)} \u00b7 starts at ${secs(e.ts / 1e6)}${args ? txt`\n${args}` : ""}`)}"></i>`;
      }).join("");
      const first = at === 0 || ordered[at - 1].pid !== row.pid;
      return `<div class="g-row${first ? " g-lane" : ""}"><div class="label">${first ? esc(lane) : ""}` +
        `${["rollout", "eval"].includes(lane) ? ` <span class="muted">slot ${esc(row.tid)}</span>` : ""}</div>` +
        `<div class="track">${bars}</div></div>`;
    }).join("");
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => `<span style="left:${f * 100}%">${secs((t0 + f * span) / 1e6)}</span>`).join("");
    const controls = `<div class="switch"><button data-act="gantt" data-gantt="step" aria-pressed="${!whole}">Step ${esc(step ?? "")}</button>` +
      `<button data-act="gantt" data-gantt="run" aria-pressed="${whole}">Whole run</button></div>` +
      `<button class="btn" data-act="perfetto" title="Chrome Trace JSON: open it at ui.perfetto.dev">Download Perfetto .trace.json</button>`;
    return `<div class="head">${ganttTitle}${controls}</div><div class="gantt"><div class="g-axis"><div></div><div class="ticks">${ticks}</div></div>${body}</div>` +
      (dropped ? `<p class="small">${dropped} more spans in this window are not drawn; download the trace to see them all.</p>` : "");
  }

  function checkpoints(snap, ov) {
    const summary = isObj(ov.checkpoints) ? ov.checkpoints : {};
    const kinds = arr(summary.kinds).filter(isObj).map((kind) => `<span class="chip">${esc(kind.kind)} \u00d7 ${esc(kind.count)}` +
      `${kind.failed ? ` \u00b7 ${esc(kind.failed)} failed` : ""}${isNum(kind.elapsed_s) && kind.elapsed_s > 0 ? ` \u00b7 ${secs(kind.elapsed_s)}` : ""}</span>`).join("");
    const resume = isObj(summary.resume) ? `<div class="resume"><b>resume from</b> <span class="chip">${esc(summary.resume.kind)}</span> ` +
      `${esc(summary.resume.name ?? "")}${summary.resume.step != null ? ` <span class="muted">step ${esc(summary.resume.step)}</span>` : ""} ` +
      `<span class="path">${esc(summary.resume.path)}</span>${copyButton(summary.resume.path)}</div>` : "";
    const saved = snap.checkpoints.map((c) => `<tr><td class="num">${esc(c.step ?? "")}</td><td><span class="chip">${esc(c.kind ?? "")}</span></td>` +
      `<td class="mono">${esc(c.name ?? "")}</td><td class="num">${c.policy_version != null ? `v${esc(c.policy_version)}` : ""}</td>` +
      `<td class="num">${isNum(c.elapsed_s) ? secs(c.elapsed_s) : ""}</td>` +
      `<td>${c.path ? `<span class="path">${esc(c.path)}</span>${copyButton(c.path)}` : ""}` +
      `${c.error ? `<span class="badge error">failed</span> <span class="muted">${esc(c.error)}</span>` : ""}</td></tr>`).join("");
    const evalKeys = ["policy_version", "num_total", "num_graded", "num_no_verdict", "num_infra_failures", "pass_at_1",
      "mean_reward", "avg_output_tokens", "length_hit_rate", "thinking_closed_rate"];
    const shown = evalKeys.filter((key) => snap.evals.some((row) => row[key] != null));
    const rate = (key) => /rate$|pass_at/.test(key);
    const evals = snap.evals.map((row) => `<tr><td class="num">${esc(row.step ?? "")}</td>` +
      shown.map((key) => `<td class="num">${rate(key) ? pct(row[key]) : num(row[key])}</td>`).join("") + `</tr>`).join("");
    return `<div class="head"><h2>Checkpoints</h2><span class="note">${esc(snap.checkpoints.length)} row(s) in checkpoints.jsonl</span>` +
      `<div class="chips">${kinds}</div></div>${resume}` +
      (saved ? `<div class="scroll-x"><table><thead><tr><th class="num">step</th><th>kind</th><th>name</th><th class="num">policy</th>` +
        `<th class="num">elapsed_s</th><th>path</th></tr></thead><tbody>${saved}</tbody></table></div>`
        : `<div class="empty">No checkpoint was logged.</div>`) +
      (evals ? `<div class="head"><h2>Evaluations</h2><span class="note">eval.jsonl \u00b7 counts before rates</span></div>` +
        `<div class="scroll-x"><table><thead><tr><th class="num">after step</th>${shown.map((key) => `<th class="num">${esc(key)}</th>`).join("")}` +
        `</tr></thead><tbody>${evals}</tbody></table></div>` : "");
  }

  // ----- small charts: one metric each, for the pinned grid and the explorer -----

  function ticksFor(lo, hi, count) {
    const stepSize = tickStep(lo, hi, count);
    const out = [];
    for (let v = Math.ceil(lo / stepSize - 1e-9) * stepSize; v <= hi + stepSize * 1e-9; v += stepSize) {
      out.push(snapZero(v, stepSize));
    }
    return out;
  }
  const axisLabel = (v, prec = 3) => Math.abs(v) >= 1e4 ? `${Number((v / 1e3).toPrecision(prec))}k`
    : Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(prec - 3) : String(Number(v.toPrecision(prec)));

  function chart(name, lines) {
    const W = 320, H = 150, L = 44, R = 10, T = 8, B = 22;
    const points = lines.flatMap((line) => line.points);
    let x0 = Math.min(...points.map((p) => p[0])), x1 = Math.max(...points.map((p) => p[0]));
    let y0 = Math.min(...points.map((p) => p[1])), y1 = Math.max(...points.map((p) => p[1]));
    if (x0 === x1) [x0, x1] = [x0 - 0.5, x1 + 0.5];
    if (y0 === y1) [y0, y1] = [y0 - (Math.abs(y0) * 0.1 || 0.5), y1 + (Math.abs(y1) * 0.1 || 0.5)];
    const pad = (y1 - y0) * 0.06;
    [y0, y1] = [y0 - pad, y1 + pad];
    const X = (v) => L + (v - x0) / (x1 - x0) * (W - L - R), Y = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
    const yTicks = ticksFor(y0, y1, 3).map((v) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}"/>` +
      `<text class="axis" x="${L - 6}" y="${(Y(v) + 3.5).toFixed(1)}" text-anchor="end">${esc(axisLabel(v))}</text>`).join("");
    const steps = [...new Set(points.map((p) => p[0]))].sort((a, b) => a - b);
    const labelled = steps.length <= 2 ? steps : [steps[0], steps[Math.floor((steps.length - 1) / 2)], steps.at(-1)];
    const xTicks = labelled.map((v, i) => `<text class="axis" x="${X(v).toFixed(1)}" y="${H - 6}" text-anchor="` +
      `${i === 0 ? "start" : i === labelled.length - 1 ? "end" : "middle"}">${esc(v)}</text>`).join("");
    const drawn = [...lines].reverse().map((line) => line.points.length === 1
      ? `<circle class="dot" cx="${X(line.points[0][0]).toFixed(1)}" cy="${Y(line.points[0][1]).toFixed(1)}" r="4" fill="${esc(line.color)}"/>`
      : `<path class="line" stroke="${esc(line.color)}" d="${line.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("")}"/>`).join("");
    S.charts[name] = { lines, steps, x0, x1, y0, y1, W, H, L, R, T, B };
    const first = lines[0].points.at(-1);
    return `<div class="chart"><div class="name" title="${esc(name)}">${pinButton(name)}<span>${esc(name)}</span></div>` +
      `<div class="last">${num(first[1], 4)}<em>step ${esc(first[0])}${lines.length > 1 ? ` \u00b7 ${esc(lines[0].id)}` : ""}</em></div>` +
      `<svg viewBox="0 0 ${W} ${H}" data-chart="${esc(name)}" role="img" aria-label="${esc(name)} by step">${yTicks}${xTicks}` +
      `<line class="grid" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/>${drawn}<g class="hover"></g></svg></div>`;
  }

  function explorerBody(snap) {
    const ids = watched().filter((id) => S.snap[id]);
    const filter = S.metricFilter.trim().toLowerCase();
    const groups = new Map();
    for (const id of ids) {
      for (const group of S.snap[id].metrics.groups) {
        if (!groups.has(group.title)) groups.set(group.title, new Set());
        for (const name of group.names) groups.get(group.title).add(name);
      }
    }
    const order = [...new Set([...snap.metrics.groups.map((g) => g.title), ...groups.keys()])];
    const sections = order.map((title) => {
      const keepAll = !filter || String(title).toLowerCase().includes(filter);  // a group name keeps its whole group
      const names = [...groups.get(title)].sort().filter((name) => keepAll || name.toLowerCase().includes(filter));
      if (!names.length) return "";
      const cards = names.map((name) => {
        const lines = metricLines(name);
        return lines.length ? chart(name, lines) : "";
      }).join("");
      return `<details class="group"${isDetailOpen(txt`group:${title}`, true) ? " open" : ""} data-k="group:${esc(title)}"><summary>${esc(title)} <span class="count">${esc(names.length)}</span>` +
        `</summary><div class="charts">${cards}</div></details>`;
    }).join("");
    const toolbar = `<div class="toolbar"><input type="search" id="metric-filter" placeholder="Search metrics or groups" ` +
      `value="${esc(S.metricFilter)}" aria-label="Search metrics or groups" />${runLegend()}<div class="grow"></div>` +
      `<button class="btn" data-act="csv">Download step metrics CSV</button></div>`;
    const none = !order.length ? `<div class="empty">No metric has been logged yet (metrics.jsonl is empty).</div>`
      : !sections ? `<div class="empty">No metric or group matches \u201c${esc(S.metricFilter)}\u201d.</div>` : "";
    return `${toolbar}${sections}${none}`;
  }

  function chartHover(svg, event) {
    const model = S.charts[svg.dataset.chart];
    if (!model) return null;
    const box = svg.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width * model.W;
    const value = model.x0 + (x - model.L) / (model.W - model.L - model.R) * (model.x1 - model.x0);
    const step = model.steps.reduce((best, s) => Math.abs(s - value) < Math.abs(best - value) ? s : best, model.steps[0]);
    const X = model.L + (step - model.x0) / (model.x1 - model.x0) * (model.W - model.L - model.R);
    const Y = (v) => model.T + (1 - (v - model.y0) / (model.y1 - model.y0)) * (model.H - model.T - model.B);
    const hits = model.lines.map((line) => ({ line, point: line.points.find((p) => p[0] === step) })).filter((h) => h.point);
    svg.querySelector(".hover").innerHTML = `<line class="cross" x1="${X.toFixed(1)}" x2="${X.toFixed(1)}" y1="${esc(model.T)}" y2="${model.H - model.B}"/>` +
      hits.map((h) => `<circle class="dot" cx="${X.toFixed(1)}" cy="${Y(h.point[1]).toFixed(1)}" r="4" fill="${esc(h.line.color)}"/>`).join("");
    return `<b>${esc(svg.dataset.chart)}</b>\n<span class="k">step</span> ${esc(step)}\n` +
      hits.map((h) => `<i class="sw" style="background:${esc(h.line.color)}"></i> ${model.lines.length > 1 ? `${esc(h.line.id)}  ` : ""}` +
        `<b>${num(h.point[1], 5)}</b>`).join("\n");
  }

  // ----- trajectories -----

  function filtered(rows) {
    const f = S.f, tag = f.tag.trim().toLowerCase(), task = f.task.trim().toLowerCase();
    return rows.filter((r) => (f.step === "" || String(r.step) === f.step)
      && (f.status === "" || r.status === f.status)
      && (f.reward === "" || (f.reward === "pos" ? r.reward > 0 : f.reward === "zero" ? r.reward != null && r.reward <= 0 : r.reward == null))
      && (!f.breaks || r.num_segments > 1)
      && (!f.flag || (f.flag === "truncated" ? Boolean(r.truncated) : f.flag === "think_open" ? r.thinking_closed === false
        : arr(r.audit).length > 0))
      && (!task || txt`${r.task_id} ${r.group_id} ${r.rollout_id}`.toLowerCase().includes(task))
      && (!tag || Object.entries(isObj(r.tags) ? r.tags : {}).some(([key, value]) => txt`${key}=${value}`.toLowerCase().includes(tag))));
  }

  const optionHtml = (value, label, current) => `<option value="${esc(value)}"${String(current) === String(value) ? " selected" : ""}>${esc(label)}</option>`;
  const stepOptionsHtml = (steps, current) => `${optionHtml("", "All steps", current)}${steps.map((s) => optionHtml(s, txt`Step ${s}`, current)).join("")}`;
  const rolloutListHtml = (shown) => shown.length
    ? shown.map((r) => `<button class="trow" data-act="select" data-i="${esc(r.i)}" aria-current="${r.i === S.sel}">` +
      `${cellHtml(r.cell)}<span><span class="id">${esc(r.rollout_id ?? txt`row ${r.i}`)}</span><span class="sub2"><span>S${esc(r.step ?? "?")}</span>` +
      `<span>${num(r.response_tokens)} tok</span>${version(r.min_policy_version, r.max_policy_version) ? `<span>${version(r.min_policy_version, r.max_policy_version)}</span>` : ""}` +
      `${r.num_segments > 1 ? `<span class="flag gold">${esc(r.num_segments)} segments</span>` : ""}` +
      `${r.truncated ? `<span class="flag red">truncated</span>` : ""}${r.thinking_closed === false ? `<span class="flag red">think open</span>` : ""}` +
      `${arr(r.audit).length ? `<span class="flag blue">audit</span>` : ""}</span></span>` +
      `<span class="rw">${r.reward != null ? num(r.reward) : esc(r.status)}</span></button>`).join("")
    : `<div class="empty">No rollout matches.</div>`;
  const trajMoreHtml = (total) => total > LIST_LIMIT
    ? `<p class="small">Showing the latest ${LIST_LIMIT}; narrow the filters to see older ones.</p>` : "";

  function rolloutDetailSig(index) {
    const light = index.rollouts[S.sel];
    if (!light) return txt`${S.run}:none`;
    const members = S.group ? index.rollouts.filter((r) => r.step === light.step && r.group_id === light.group_id) : [light];
    return JSON.stringify([S.run, S.sel, S.group, members.map((r) => {
      const key = txt`${S.run}:${r.i}`;
      const row = own(S.detail, key);
      const state = row === undefined ? "u" : row === null ? "p" : row.missing ? txt`m:${row.missing}` : "d";
      return [r.i, r.step, r.status, r.reward, r.response_tokens, r.num_segments, arr(r.audit).join(","), state];
    })]);
  }

  function rolloutListSig(shown) {
    return JSON.stringify([S.sel, shown.map((r) => [r.i, r.cell, r.reward, r.status, arr(r.audit).length])]);
  }

  function trajSnapshot(index) {
    const rows = filtered(index.rollouts);
    const f = S.f;
    const steps = [...new Set(index.rollouts.map((r) => r.step))].sort((a, b) => a - b);
    if (f.step !== "" && !steps.some((s) => String(s) === f.step)) steps.push(f.step);  // a drill-down to a step with no rollout
    // Pin the currently viewed rollout whenever it still exists: newer steps never steal the reader's selection.
    if (S.sel == null || !index.rollouts[S.sel]) S.sel = rows.length ? rows[rows.length - 1].i : null;
    const shown = rows.slice(-LIST_LIMIT).reverse();
    return {
      rows, f, steps, shown,
      stepsSig: JSON.stringify([steps, f.step]),
      listSig: rolloutListSig(shown),
      detailSig: rolloutDetailSig(index),
      moreSig: rows.length > LIST_LIMIT ? 1 : 0,
      countText: txt`${rows.length} of ${index.rollouts.length}`,
    };
  }

  function insertOption(selectEl, value, label, beforeEl = null) {
    const optionEl = document.createElement("option");
    optionEl.value = value;
    optionEl.textContent = label;
    if (beforeEl && typeof selectEl.insertBefore === "function") selectEl.insertBefore(optionEl, beforeEl);
    else selectEl.append(optionEl);
  }

  function patchTrajectories(page, snap, fromAuto) {
    const root = page.querySelector?.('[data-view="trajectories"]');
    const index = S.index[S.run];
    if (!root || !index || !index.rollouts.length || !S.view || S.view.tab !== "trajectories" || S.view.run !== S.run) {
      return false;
    }
    const prev = S.view;
    const prevSel = prev.sel;
    const state = trajSnapshot(index);
    const stepSelect = root.querySelector('[data-f="step"]');
    if (stepSelect && state.stepsSig !== prev.stepsSig) {
      const focusedStep = fromAuto && document.activeElement === stepSelect && S.blurred !== stepSelect;
      if (!focusedStep) {
        stepSelect.innerHTML = stepOptionsHtml(state.steps, state.f.step);
        stepSelect.value = state.f.step;
        prev.stepsSig = state.stepsSig;
        prev.staleSelect = false;
      } else {
        const haveSteps = new Set(Array.from(stepSelect.children || [], (o) => o.value));
        for (const s of state.steps) {
          const val = String(s);
          if (!haveSteps.has(val)) { insertOption(stepSelect, val, txt`Step ${s}`); haveSteps.add(val); }
        }
        stepSelect.value = state.f.step;
        const expectedSteps = ["", ...state.steps.map(String)];
        const actualSteps = Array.from(stepSelect.children || [], (o) => o.value);
        if (actualSteps.length === expectedSteps.length && actualSteps.every((v, idx) => v === expectedSteps[idx])) {
          prev.stepsSig = state.stepsSig;
          prev.staleSelect = false;
        } else {
          prev.staleSelect = true;
        }
      }
    }
    if (!fromAuto) {
      for (const name of ["status", "reward", "flag", "task", "tag"]) {
        const ctrl = root.querySelector(txt`[data-f="${name}"]`);
        if (ctrl && ctrl.value !== state.f[name]) ctrl.value = state.f[name];
      }
      const breaks = root.querySelector('[data-f="breaks"]');
      if (breaks) breaks.checked = Boolean(state.f.breaks);
      const grp = root.querySelector('[data-f="group"]');
      if (grp) grp.checked = Boolean(S.group);
    }
    const countEl = root.querySelector('[data-part="t-count"]');
    if (countEl && countEl.textContent !== state.countText) countEl.textContent = state.countText;
    const tlistEl = root.querySelector('[data-scroll="tlist"]');
    if (tlistEl && state.listSig !== prev.listSig) {
      const top = tlistEl.scrollTop;
      const prevHeight = tlistEl.scrollHeight || 0;
      const nextFirst = state.shown.length ? state.shown[0].i : null;
      tlistEl.innerHTML = rolloutListHtml(state.shown);
      const nextHeight = tlistEl.scrollHeight || 0;
      const prepended = fromAuto && top > 0 && nextHeight > prevHeight
        && prev.firstShown != null && nextFirst !== prev.firstShown;
      tlistEl.scrollTop = prepended ? top + (nextHeight - prevHeight) : top;
      if (!fromAuto && S.sel !== prevSel) tlistEl.querySelector("[aria-current='true']")?.scrollIntoView?.({ block: "nearest" });
      prev.listSig = state.listSig;
      prev.firstShown = nextFirst;
    }
    const moreEl = root.querySelector('[data-part="t-more"]');
    if (moreEl && state.moreSig !== prev.moreSig) {
      moreEl.innerHTML = trajMoreHtml(state.rows.length);
      prev.moreSig = state.moreSig;
    }
    const detailEl = root.querySelector('[data-part="t-detail"]');
    if (detailEl && state.detailSig !== prev.detailSig) {
      const cols = detailEl.querySelector('[data-scroll="cols"]');
      const colsAt = cols ? [cols.scrollLeft, cols.scrollTop] : null;
      const winX = window.scrollX || 0, winY = window.scrollY || 0;
      detailEl.innerHTML = detailPane(index);
      const nextCols = detailEl.querySelector('[data-scroll="cols"]');
      if (nextCols && colsAt) [nextCols.scrollLeft, nextCols.scrollTop] = colsAt;
      if (fromAuto) window.scrollTo?.(winX, winY);
      else if (!colsAt) detailEl.querySelector(".traj.sel")?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
      prev.detailSig = rolloutDetailSig(index);
    }
    prev.sel = S.sel;
    return true;
  }

  function trajectories(snap) {
    const index = S.index[S.run];
    if (!index) { S.view = null; return `<div class="empty">Reading the rollouts\u2026</div>`; }
    if (!index.rollouts.length) {
      S.view = null;
      return `<div class="empty"><h3>No trajectories in this run</h3><p>Nothing was written to <code>rollouts.jsonl</code>. ` +
        `A recipe logs one row per episode with <code>writer.log_rollout(rollout_row(trajectory, step=step))</code> ` +
        `from <code>mint_cookbook.obs.records</code>. SFT and DPO runs usually have none.</p></div>`;
    }
    const state = trajSnapshot(index);
    const f = state.f;
    const bar = `<div class="filters">` +
      `<span class="select"><select data-f="step" aria-label="Step">${stepOptionsHtml(state.steps, f.step)}</select></span>` +
      `<span class="select"><select data-f="status" aria-label="Outcome">${optionHtml("", "Any outcome", f.status)}${optionHtml("verdict", "verdict", f.status)}` +
      `${optionHtml("no_verdict", "no_verdict", f.status)}${optionHtml("infra_failure", "infra_failure", f.status)}</select></span>` +
      `<span class="select"><select data-f="reward" aria-label="Reward">${optionHtml("", "Any reward", f.reward)}${optionHtml("pos", "reward > 0", f.reward)}` +
      `${optionHtml("zero", "reward \u2264 0", f.reward)}${optionHtml("none", "no reward", f.reward)}</select></span>` +
      `<span class="select"><select data-f="flag" aria-label="Flag">${optionHtml("", "Any flag", f.flag)}` +
      `${FLAGS.map(([id, label]) => optionHtml(id, label, f.flag)).join("")}</select></span>` +
      `<input type="text" data-f="task" placeholder="task / prompt id" value="${esc(f.task)}" aria-label="Task or prompt id" />` +
      `<input type="text" data-f="tag" placeholder="tag, e.g. kind=agentic" value="${esc(f.tag)}" aria-label="Tag" />` +
      `<label><input type="checkbox" data-f="breaks"${f.breaks ? " checked" : ""} /> multi-segment TITO only</label>` +
      `<label><input type="checkbox" data-f="group"${S.group ? " checked" : ""} /> compare the whole group</label>` +
      `<div class="grow"></div><span class="small" data-part="t-count">${esc(state.countText)}</span>` +
      `<button class="btn mini" data-act="clear">Clear</button></div>`;
    const pane = detailPane(index);
    S.view = {
      tab: "trajectories", run: S.run, sel: S.sel,
      firstShown: state.shown.length ? state.shown[0].i : null,
      stepsSig: state.stepsSig, listSig: state.listSig, detailSig: rolloutDetailSig(index), moreSig: state.moreSig,
    };
    return `<div data-view="trajectories">${bar}<div class="two"><div><div class="tlist" data-scroll="tlist">${rolloutListHtml(state.shown)}</div>` +
      `<div data-part="t-more">${trajMoreHtml(state.rows.length)}</div></div>` +
      `<div class="detail" data-part="t-detail">${pane}</div></div></div>`;
  }

  function detailPane(index) {
    const light = index.rollouts[S.sel];
    if (!light) return `<div class="empty">Select a rollout.</div>`;
    const members = S.group ? index.rollouts.filter((r) => r.step === light.step && r.group_id === light.group_id) : [light];
    const cards = members.map((r) => {
      const key = txt`${S.run}:${r.i}`;
      if (!(key in S.detail)) {
        S.detail[key] = null;
        api("rollout", { run: S.run, i: r.i }).then((row) => { S.detail[key] = row; },
          (error) => { S.detail[key] = { missing: String(error.message || error) }; }).then(() => render());
      }
      return trajectory(r, S.detail[key], r.i === S.sel && members.length > 1);
    }).join("");
    const head = S.group ? `<p class="small" style="margin-bottom:10px">Group ${esc(light.group_id)} at step ${esc(light.step)}: ` +
      `${esc(members.length)} rollouts of the same prompt, side by side.</p>` : "";
    return `${head}<div class="${members.length > 1 ? "cols" : ""}" data-scroll="cols">${cards}</div>`;
  }

  // "<think>reasoning</think>answer": the reasoning is folded, and an unclosed block is said to be unclosed.
  function splitThinking(text) {
    const open = text.indexOf("<think>"), close = text.indexOf("</think>");
    if (close >= 0) return { before: open >= 0 && open < close ? text.slice(0, open) : "", thinking: text.slice(open >= 0 && open < close ? open + 7 : 0, close), answer: text.slice(close + 8), closed: true };
    if (open >= 0) return { before: text.slice(0, open), thinking: text.slice(open + 7), answer: "", closed: false };
    return { before: "", thinking: null, answer: text, closed: true };
  }

  function responseHtml(text, key) {
    const parts = splitThinking(text);
    if (parts.thinking == null) return `<div class="text">${esc(text)}</div>`;
    const dk = txt`${key}:think`;
    return (parts.before.trim() ? `<div class="text">${esc(parts.before)}</div>` : "") +
      `<details class="fold think"${isDetailOpen(dk) ? " open" : ""} data-k="${esc(dk)}"><summary>thinking \u00b7 ${esc(parts.thinking.length)} chars \u00b7 ` +
      `${parts.closed ? "closed" : `<span class="flag red">never closed</span>`}</summary><pre>${esc(parts.thinking.replace(/^\n|\n$/g, ""))}</pre></details>` +
      (parts.answer.trim() ? `<div class="text">${esc(parts.answer.replace(/^\n/, ""))}</div>` : `<div class="small">No visible answer: the response ended inside the reasoning block.</div>`);
  }

  function trajectory(light, row, selected) {
    const key = txt`r${light.i}`;
    const scores = isObj(light.scores) ? light.scores : {}, tags = isObj(light.tags) ? light.tags : {};
    const head = `<div class="traj-head">${cellHtml(light.cell)}<span class="rid">${esc(light.rollout_id ?? txt`row ${light.i}`)}</span>` +
      `<span class="badge ${light.status === "verdict" ? "ok" : light.status === "infra_failure" ? "error" : "info"}">${esc(light.status)}</span>` +
      `${light.rollout_id ? copyButton(light.rollout_id) : ""}</div>` +
      `<div class="traj-meta"><span>step <b>${esc(light.step ?? "?")}</b></span><span>task <b class="mono">${esc(light.task_id ?? "?")}</b></span>` +
      `<span>reward <b>${light.reward != null ? num(light.reward) : "none"}</b></span>` +
      (light.advantage != null ? `<span>advantage <b>${num(light.advantage)}</b></span>` : "") +
      Object.entries(scores).map(([name, value]) => `<span>${esc(name)} <b>${num(value)}</b></span>`).join("") +
      `<span>${num(light.prompt_tokens)} prompt + ${num(light.response_tokens)} sampled tokens</span>` +
      (light.num_turns != null ? `<span>${esc(light.num_turns)} turn(s)</span>` : "") + `</div>` +
      (light.detail ? `<div class="small">${esc(light.detail)}</div>` : "") +
      (Object.keys(tags).length ? `<div class="chips">${Object.entries(tags).map(([k, v]) => `<span class="chip">${esc(k)}=${esc(v)}</span>`).join("")}</div>` : "");
    // A row is shown as it was logged: `segments`, `turns` and `policy_versions` may be missing or not lists.
    const logged = isObj(row) && Array.isArray(row.segments);
    const rowSegments = logged ? row.segments.filter(isObj) : [];
    let body;
    if (row == null) body = `<div class="empty">Reading\u2026</div>`;
    else if (row.missing) body = `<div class="empty">This rollout's full row is ${esc(row.missing)}: only the most recent rows are bundled.</div>`;
    else if (!rowSegments.length) {
      body = light.status === "infra_failure" || !logged
        ? `<div class="seg"><div class="small">${logged ? "No tokens: the episode failed before the model answered." : "This row has no <code>segments</code> list; shown as logged."}</div>` +
          (logged ? "" : `<pre class="text">${esc(JSON.stringify(row, null, 2))}</pre>`) + `</div>`
        : `<div class="seg"><div class="small">No tokens were recorded for this episode.</div></div>`;
    } else {
      body = rowSegments.map((seg, position) => {
        const b = isObj(seg.prefix_break) ? seg.prefix_break : null;
        const brk = b ? `<div class="break">Prefix break: this segment's prompt (${num(b.prompt_tokens)} tokens) matches only the first ` +
          `${num(b.shared_tokens)} of the previous segment's ${num(b.previous_tokens)} tokens, so it is trained as its own datum and never joined to it.</div>` : "";
        const turns = arr(seg.turns).filter(isObj).map((turn) => {
          const tk = txt`${key}:s${seg.index}:t${turn.turn}`;
          const pk = txt`${tk}:prompt`;
          const prompt = turn.prompt_text != null ? `<details class="fold"${isDetailOpen(pk) ? " open" : ""} data-k="${esc(pk)}"><summary>prompt \u00b7 +${num(turn.prompt_tokens)} tokens</summary>` +
            `<pre>${esc(turn.prompt_text)}</pre></details>` : `<div class="small">prompt: +${num(turn.prompt_tokens)} tokens (text not logged)</div>`;
          const answer = turn.response_text != null ? responseHtml(String(turn.response_text), tk)
            : `<div class="small">response: ${num(turn.response_tokens)} tokens (text not logged)</div>`;
          return `<div class="turn"><div class="turn-meta"><span>turn ${esc(turn.turn)}</span><span>v${esc(turn.policy_version)}</span>` +
            `<span>${num(turn.response_tokens)} sampled</span><span>stop: ${esc(turn.stop_reason)}</span>` +
            `${turn.stop_reason === "length" ? `<span class="flag red">truncated</span>` : ""}` +
            `${turn.thinking_closed === false ? `<span class="flag red">think open</span>` : turn.thinking_closed ? `<span class="flag">think closed</span>` : ""}` +
            `${turn.stale_masked ? `<span class="flag gold">stale-masked: weight 0</span>` : ""}</div>${prompt}${answer}</div>`;
        }).join("");
        const audited = arr(light.audit).includes(seg.index);
        const ordinal = isNum(seg.index) ? seg.index + 1 : position + 1;
        return `<div class="seg"><h4>Segment ${esc(ordinal)}/${esc(rowSegments.length)} <span class="n">` +
          `${arr(seg.policy_versions).map((v) => `v${esc(v)}`).join(", ")} \u00b7 ` +
          `${num(seg.num_tokens)} tokens (${num(seg.prompt_tokens)} prompt, ${num(seg.response_tokens)} sampled)</span>` +
          `${seg.truncated ? `<span class="flag red">truncated</span>` : ""}${seg.stale_masked ? `<span class="flag gold">stale-masked</span>` : ""}` +
          `<span class="grow"></span><button class="btn mini" data-act="audit" data-i="${esc(light.i)}" data-seg="${esc(seg.index)}"${audited ? "" : " disabled"} ` +
          `title="${audited ? "Open this segment token by token" : "No token audit row was logged for this segment"}">Token audit \u2192</button></h4>${brk}${turns}</div>`;
      }).join("");
    }
    return `<article class="traj${selected ? " sel" : ""}">${head}${body}</article>`;
  }

  // ----- token audit -----

  const auditOptionLabel = (r) => txt`S${r.step} \u00b7 ${r.rollout_id} \u00b7 ${r.reward != null ? txt`reward ${num(r.reward)}` : String(r.status ?? "")}${r.num_segments > 1 ? txt` \u00b7 ${r.num_segments} segments` : ""}`;
  const auditOptionsHtml = (audited) => audited.slice(-LIST_LIMIT).reverse().map((r) =>
    `<option value="${esc(r.i)}"${r.i === S.sel ? " selected" : ""}>S${esc(r.step)} \u00b7 ${esc(r.rollout_id)} \u00b7 ` +
    `${r.reward != null ? `reward ${num(r.reward)}` : esc(r.status)}${r.num_segments > 1 ? ` \u00b7 ${esc(r.num_segments)} segments` : ""}</option>`).join("");
  const auditSegsHtml = (light, segCount) => `<div class="switch">${Array.from({ length: segCount }, (_, s) =>
    `<button data-act="seg" data-seg="${esc(s)}" aria-pressed="${s === S.seg}"${arr(light.audit).includes(s) ? "" : " disabled"}>Segment ${esc(s + 1)}/${esc(segCount)}</button>`).join("")}</div>`;
  const auditModesHtml = () => `<div class="switch">${MODES.map(([id, label]) =>
    `<button data-act="mode" data-mode="${esc(id)}" aria-pressed="${id === S.mode}">${esc(label)}</button>`).join("")}</div>`;
  const auditStepNoteHtml = (atStep) => S.step == null ? "" : `<span class="small">step ${esc(S.step)} is locked: ` +
    `${atStep.length ? `${esc(atStep.length)} audited rollout(s) there` : "no token audit was logged for it"}</span>`;

  function auditContent(data) {
    if (data == null) return `<div class="empty">Reading\u2026</div>`;
    const row = !isObj(data) || data.missing ? null : arr(data.segments).filter(isObj).find((r) => r.segment_index === S.seg);
    if (!row) return `<div class="empty">This segment's token audit is ${esc((isObj(data) && data.missing) || "missing")}.</div>`;
    S.token = row;
    return auditBody(row);
  }

  function auditSnapshot(index) {
    const audited = index.rollouts.filter((r) => arr(r.audit).length);
    if (!audited.length) return null;
    const atStep = S.step == null ? [] : audited.filter((r) => r.step === S.step);
    if (S.sel == null || !arr(index.rollouts[S.sel]?.audit).length) {
      S.sel = (atStep.length ? atStep : audited).at(-1).i;  // the locked step's newest audited rollout, else the newest
      S.seg = 0;
    }
    const light = index.rollouts[S.sel];
    if (!arr(light.audit).includes(S.seg)) S.seg = light.audit[0];
    const key = txt`${S.run}:${S.sel}`;
    if (!(key in S.audit)) {
      S.audit[key] = null;
      api("audit", { run: S.run, i: S.sel }).then((data) => { S.audit[key] = data; },
        (error) => { S.audit[key] = { missing: String(error.message || error) }; }).then(() => render());
    }
    const data = S.audit[key];
    const segCount = Math.max(Number(light.num_segments) || 0, ...arr(light.audit).filter(isNum).map((s) => s + 1), 1);
    const row = !isObj(data) || data.missing ? null : arr(data.segments).filter(isObj).find((r) => r.segment_index === S.seg);
    const dataState = data == null ? "p" : data.missing ? txt`m:${data.missing}` : row ? txt`d:${arr(row.token_ids).length}` : "x";
    return {
      audited, atStep, light, data, segCount,
      pickerSig: JSON.stringify([S.sel, audited.slice(-LIST_LIMIT).map((r) => r.i)]),
      segsSig: JSON.stringify([S.sel, S.seg, segCount, arr(light.audit)]),
      modesSig: S.mode,
      noteSig: JSON.stringify([S.step, atStep.length]),
      bodySig: JSON.stringify([S.run, S.sel, S.seg, S.mode, dataState]),
    };
  }

  function patchAudit(page, snap, fromAuto) {
    const root = page.querySelector?.('[data-view="audit"]');
    const index = S.index[S.run];
    if (!root || !index || !S.view || S.view.tab !== "audit" || S.view.run !== S.run) return false;
    const state = auditSnapshot(index);
    if (!state) return false;
    const prev = S.view;
    const rolloutSelect = root.querySelector("#audit-rollout");
    if (rolloutSelect && state.pickerSig !== prev.pickerSig) {
      const focusedRollout = fromAuto && document.activeElement === rolloutSelect && S.blurred !== rolloutSelect;
      if (!focusedRollout) {
        rolloutSelect.innerHTML = auditOptionsHtml(state.audited);
        rolloutSelect.value = String(S.sel);
        prev.pickerSig = state.pickerSig;
        prev.staleSelect = false;
      } else {
        const recentAudited = state.audited.slice(-LIST_LIMIT).reverse();
        const haveRollouts = new Set(Array.from(rolloutSelect.children || [], (o) => o.value));
        const firstOption = (rolloutSelect.children && rolloutSelect.children[0]) || null;
        for (const r of recentAudited) {
          const val = String(r.i);
          if (!haveRollouts.has(val)) { insertOption(rolloutSelect, val, auditOptionLabel(r), firstOption); haveRollouts.add(val); }
        }
        rolloutSelect.value = String(S.sel);
        const expectedRollouts = recentAudited.map((r) => String(r.i));
        const actualRollouts = Array.from(rolloutSelect.children || [], (o) => o.value);
        if (actualRollouts.length === expectedRollouts.length && actualRollouts.every((v, idx) => v === expectedRollouts[idx])) {
          prev.pickerSig = state.pickerSig;
          prev.staleSelect = false;
        } else {
          prev.staleSelect = true;
        }
      }
    }
    const segsEl = root.querySelector('[data-part="a-segs"]');
    if (segsEl && state.segsSig !== prev.segsSig) {
      segsEl.innerHTML = auditSegsHtml(state.light, state.segCount);
      prev.segsSig = state.segsSig;
    }
    const noteEl = root.querySelector('[data-part="a-note"]');
    if (noteEl && state.noteSig !== prev.noteSig) {
      noteEl.innerHTML = auditStepNoteHtml(state.atStep);
      prev.noteSig = state.noteSig;
    }
    const openBtn = root.querySelector('[data-part="a-open"]');
    if (openBtn) openBtn.dataset.i = String(S.sel);
    const modesEl = root.querySelector('[data-part="a-modes"]');
    if (modesEl && state.modesSig !== prev.modesSig) {
      modesEl.innerHTML = auditModesHtml();
      prev.modesSig = state.modesSig;
    }
    const bodyEl = root.querySelector('[data-part="a-body"]');
    if (bodyEl && state.bodySig !== prev.bodySig) {
      const winX = window.scrollX || 0, winY = window.scrollY || 0;
      bodyEl.innerHTML = auditContent(state.data);
      if (fromAuto) window.scrollTo?.(winX, winY);
      prev.bodySig = state.bodySig;
    }
    return true;
  }

  function audit(snap) {
    const index = S.index[S.run];
    if (!index) { S.view = null; return `<div class="empty">Reading the rollouts\u2026</div>`; }
    const state = auditSnapshot(index);
    if (!state) {
      S.view = null;
      return `<div class="empty"><h3>No token-level data in this run</h3><p>The token audit reads <code>token_audit.jsonl</code>, ` +
        `which this run did not write. It is optional: a recipe adds it with ` +
        `<code>writer.log_token_audit(token_audit_row(trajectory, segment_idx, step=step, weights=..., trainer_logprobs=...))</code> ` +
        `from <code>mint_cookbook.obs.records</code>, for the segments it wants to inspect.</p>` +
        `<p>The Trajectories tab still shows every logged rollout.</p></div>`;
    }
    const picker = `<span class="select"><select id="audit-rollout" aria-label="Rollout">${auditOptionsHtml(state.audited)}</select></span>`;
    const bar = `<div class="toolbar">${picker}<span data-part="a-segs">${auditSegsHtml(state.light, state.segCount)}</span>` +
      `<span data-part="a-note">${auditStepNoteHtml(state.atStep)}</span><div class="grow"></div>` +
      `<button class="btn" data-act="open" data-part="a-open" data-i="${esc(S.sel)}">Open trajectory</button></div>` +
      `<div class="toolbar" data-part="a-modes">${auditModesHtml()}</div>`;
    const body = auditContent(state.data);
    S.view = {
      tab: "audit", run: S.run,
      pickerSig: state.pickerSig, segsSig: state.segsSig, modesSig: state.modesSig,
      noteSig: state.noteSig, bodySig: state.bodySig,
    };
    return `<div data-view="audit">${bar}<div data-part="a-body">${body}</div></div>`;
  }

  const mix = (color, share) => `color-mix(in srgb, ${esc(color)} ${Math.round(Math.min(Math.max(share, 0), 1) * 100)}%, transparent)`;
  const DRIFT_CAP = 1.0, RATIO_CAP = Math.log(4);

  // An audit row is shown as it was logged: every per-token array is optional and may be shorter than the tokens.
  const versionSpans = (row) => arr(row.version_spans).filter(isObj);
  const tokenVersion = (ranges, i) => ranges.find((span) => i >= span.start && i < span.end) || null;

  function auditBody(row) {
    const ids = arr(row.token_ids), n = ids.length;
    const at = (name, i) => Array.isArray(row[name]) ? row[name][i] : null;
    const maxWeight = Math.max(...arr(row.weights).filter(isNum), 0) || 1;
    const policySpans = versionSpans(row);
    const versions = [...new Set(policySpans.map((span) => span.policy_version))].sort((a, b) => a - b);
    let trained = 0, masked = 0, sampled = 0, worst = 0;
    const spans = [];
    for (let i = 0; i < n; i += 1) {
      const action = Array.isArray(row.action_mask) ? row.action_mask[i] === 1 : at("behavior_logprobs", i) != null;
      const span = tokenVersion(policySpans, i);
      const classes = ["tk", action ? "act" : "prompt"];
      let background = "";
      const weight = at("weights", i), q = at("behavior_logprobs", i), p = at("trainer_logprobs", i), ratio = at("ratios", i);
      if (action) {
        sampled += 1;
        if (isNum(weight) && weight > 0) trained += 1;
        if (at("mis_masked", i)) masked += 1;
        if (isNum(q) && isNum(p)) worst = Math.max(worst, Math.abs(p - q));
      }
      if (S.mode === "weight" && action) {
        if (isNum(weight) && weight > 0) background = mix("var(--accent)", 0.15 + 0.4 * weight / maxWeight);
        else classes.push("off");
      } else if (S.mode === "drift" && action && isNum(q) && isNum(p)) {
        background = mix("var(--red)", 0.06 + 0.7 * Math.min(Math.abs(p - q) / DRIFT_CAP, 1));
      } else if (S.mode === "ratio" && action && isNum(ratio)) {
        const log = Math.log(Math.max(ratio, 1e-9));
        background = mix(log < 0 ? "var(--s1)" : "var(--s8)", 0.05 + 0.7 * Math.min(Math.abs(log) / RATIO_CAP, 1));
        if (at("mis_masked", i)) classes.push("mis");
      } else if (S.mode === "version" && action && span) {
        background = mix(`var(--s${versions.indexOf(span.policy_version) % SLOTS + 1})`, 0.34);
        if (span.stale_masked) classes.push("stale");
      }
      const raw = Array.isArray(row.token_texts) ? String(row.token_texts[i]) : txt`#${ids[i]} `;
      let text = raw, lineBreak = "";
      if (/^<\|.*\|>$|^<\/?[A-Za-z_]+>$/.test(raw)) classes.push("sp");
      else if (raw === "\n") { text = "\u21b5"; lineBreak = "\n"; classes.push("ctl"); }
      else if (/^\s+$/.test(raw)) { text = raw.replace(/ /g, "\u00b7").replace(/\t/g, "\u2192").replace(/\n/g, "\u21b5"); classes.push("ws"); }
      else if (/[\u0000-\u0008\u000b-\u001f\u007f]/.test(raw)) {
        text = raw.replace(/[\u0000-\u001f\u007f]/g, (c) => txt`\\x${c.charCodeAt(0).toString(16).padStart(2, "0")}`);
        classes.push("ctl");
      }
      spans.push(`<span class="${classes.join(" ")}" data-t="${esc(i)}"${background ? ` style="background:${background}"` : ""}>${esc(text)}</span>${lineBreak}`);
    }
    const band = row.mask_low != null || row.mask_high != null
      ? `MIS band [${esc(row.mask_low ?? "0")}, ${esc(row.mask_high ?? "\u221e")}]` : "no MIS band configured";
    const ramp = (color, low, high, shares = [0.1, 0.3, 0.5, 0.75]) =>
      `<span class="ramp">${esc(low)}${shares.map((s) => `<i style="background:${mix(color, s)}"></i>`).join("")}${esc(high)}</span>`;
    const legend = S.mode === "weight"
      ? `<span>${ramp("var(--accent)", "weight low", "high")}</span><span><i class="tk off" style="width:14px;height:10px"></i>sampled, weight 0 (not in the loss)</span><span class="muted">grey text: prompt / observation tokens</span>`
      : S.mode === "drift"
        ? `<span>${ramp("var(--red)", "|log p \u2212 log q| 0", txt`\u2265 ${DRIFT_CAP} nat`)}</span><span class="muted">p: trainer logprob \u00b7 q: sampler logprob</span>`
        : S.mode === "ratio"
          ? `<span>${ramp("var(--s1)", "ratio \u2264 1/4", "", [0.75, 0.5, 0.3, 0.1])}${ramp("var(--s8)", " 1 ", "ratio \u2265 4")}</span>` +
            `<span><i class="tk mis" style="width:14px;height:10px"></i>MIS masked \u00b7 ${band}</span>`
          : versions.map((v) => `<span><i style="background:${mix(`var(--s${versions.indexOf(v) % SLOTS + 1})`, 0.5)}"></i>policy v${esc(v)}</span>`).join("") +
            `<span><span class="tk stale">abc</span>&nbsp;stale-masked span</span>`;
    const missing = S.mode !== "weight" && S.mode !== "version" && !Array.isArray(row.trainer_logprobs)
      ? `<p class="small">This segment was logged without trainer logprobs, so there is no drift or ratio to colour.</p>` : "";
    return `<div class="audit-stats"><span><b>${esc(row.rollout_id)}</b> \u00b7 step ${esc(row.step)} \u00b7 segment ` +
      `${esc(isNum(row.segment_index) ? row.segment_index + 1 : "?")}/${esc(row.num_segments ?? "?")}</span>` +
      `<span><b>${num(n)}</b> tokens</span><span><b>${num(sampled)}</b> sampled</span><span><b>${num(trained)}</b> in the loss</span>` +
      `<span><b>${num(masked)}</b> MIS masked</span><span>max |\u0394 logprob| <b>${num(worst)}</b></span></div>` +
      `<div class="legend" style="margin-bottom:12px">${legend}</div>${missing}<div class="tokens">${spans.join("")}</div>`;
  }

  function tokenTip(i) {
    const row = S.token;
    if (!row) return null;
    const at = (name) => Array.isArray(row[name]) ? row[name][i] : null;
    const span = tokenVersion(versionSpans(row), i);
    const action = Array.isArray(row.action_mask) ? row.action_mask[i] === 1 : at("behavior_logprobs") != null;
    const cells = [["index", i], ["text", Array.isArray(row.token_texts) ? JSON.stringify(String(row.token_texts[i])) : "(not logged)"],
      ["token_id", at("token_ids")], ["kind", action ? "sampled by the policy" : "prompt / observation"],
      ["behavior_lp", num(at("behavior_logprobs"), 5)], ["trainer_lp", num(at("trainer_logprobs"), 5)],
      ["ratio", num(at("ratios"), 5)], ["weight", num(at("weights"), 5)],
      ["mis_masked", at("mis_masked") == null ? "\u2013" : String(at("mis_masked"))],
      ["policy_version", span ? txt`v${span.policy_version}${span.stale_masked ? " (stale-masked)" : ""}` : "\u2013"]];
    return `<table>${cells.map(([k, v]) => `<tr><td class="k">${esc(k)}</td><td>${esc(v)}</td></tr>`).join("")}</table>`;
  }

  // ----- actions -----

  function toast(message) {
    const node = $("toast");
    node.textContent = message;
    node.hidden = false;
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => { node.hidden = true; }, 1600);
  }

  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch (error) {
      const area = document.createElement("textarea");
      area.value = text;
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.append(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    toast("Copied");
  }

  function download(name, text, type) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([text], { type }));
    link.download = name;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  const fileName = (id) => String(id).replace(/[^A-Za-z0-9._-]+/g, "_");

  function selectRun(id) {
    S.run = id;
    S.cmp = S.cmp.filter((other) => other !== id);
    S.step = S.sel = null;
    S.seg = 0;
    S.view = null;
    S.pendingRender = false;
    refresh(true);
  }

  function setTheme() {
    const order = ["auto", "light", "dark"];
    const next = order[(order.indexOf(document.documentElement.dataset.theme || "auto") + 1) % order.length];
    if (next === "auto") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("mint-obs-theme", next);
    } catch (error) { /* storage may be unavailable for a local file */ }
    chrome();
  }

  // Open `tab` at `step` with the filter a finding or a locked step asks for. Only known values are applied.
  function drill(tab, step, filter) {
    const asked = isObj(filter) ? filter : {};
    if (isNum(step)) S.step = step;
    if (tab === "trajectories") {
      S.f = { ...noFilter(), step: isNum(step) ? String(step) : "", status: STATUSES.includes(asked.status) ? asked.status : "",
        flag: FLAGS.some(([id]) => id === asked.flag) ? asked.flag : "", breaks: asked.breaks === true };
      S.group = asked.group === true;
      S.sel = null;
    } else if (tab === "audit") {
      S.sel = null;
      S.seg = 0;
      if (MODES.some(([id]) => id === asked.mode)) S.mode = asked.mode;
    }
    S.tab = TABS.some(([id]) => id === tab) ? tab : "overview";
    refresh(true);
  }

  const ACTIONS = {
    tab(el) { S.tab = el.dataset.tab; refresh(true); },
    auto() {
      S.auto = !S.auto;
      S.countdown = REFRESH_S;
      chrome();
      if (S.auto) {
        if (S.pendingRender) { S.pendingRender = false; render(true); }
        if (!BUNDLE) refresh(false, true);
      }
    },
    refresh() { refresh(true); },
    theme: setTheme,
    copy(el) { copy(el.dataset.copy); },
    step(el) { S.step = Number(el.dataset.step); render(); },
    latest() { S.step = null; render(); },
    goto(el) { drill(el.dataset.tab, Number(el.dataset.step), {}); },
    drill(el) {
      const target = arr(S.snap[S.run]?.diagnostics)[Number(el.dataset.d)]?.drill;
      if (isObj(target)) drill(target.tab, target.step, target.filter);
    },
    ema() { S.ema = !S.ema; render(); },
    pin(el) {
      const name = el.dataset.metric;
      S.pins = S.pins.includes(name) ? S.pins.filter((other) => other !== name) : [...S.pins, name].slice(-PIN_LIMIT);
      savePins();
      render();
    },
    gantt(el) { S.gantt = el.dataset.gantt; render(); },
    metric(el) { S.tab = "overview"; S.explorer = true; S.metricFilter = el.dataset.metric; refresh(true); },
    open(el) {
      const i = Number(el.dataset.i);
      const group = S.snap[S.run]?.groups.find((g) => arr(g.cells).some((cell) => cell[0] === i));
      const row = S.index[S.run]?.rollouts[i] ?? (group && { step: group.step, group_id: group.group_id });
      S.sel = i;
      S.tab = "trajectories";
      S.f = { ...noFilter(), step: row ? String(row.step ?? "") : "", task: row ? String(row.group_id) : "" };
      refresh(true);
    },
    group(el) {
      S.tab = "trajectories";
      S.f = { ...noFilter(), step: el.dataset.step, task: el.dataset.task };
      S.sel = null;
      S.group = true;
      refresh(true);
    },
    select(el) { S.sel = Number(el.dataset.i); render(); },
    clear() { S.f = noFilter(); render(); },
    audit(el) { S.sel = Number(el.dataset.i); S.seg = Number(el.dataset.seg); S.tab = "audit"; refresh(true); },
    seg(el) { S.seg = Number(el.dataset.seg); render(); },
    mode(el) { S.mode = el.dataset.mode; render(); },
    async csv() { download(txt`${fileName(S.run)}.metrics.csv`, await api("csv", { run: S.run }), "text/csv"); },
    async perfetto() {
      const trace = S.trace[S.run]?.trace ?? await api("trace", { run: S.run });
      download(txt`${fileName(S.run)}.trace.json`, JSON.stringify(trace), "application/json");
    },
  };

  function listen() {
    document.addEventListener("click", (event) => {
      const el = event.target.closest("[data-act]");
      if (!el || el.disabled) return;
      if (el.tagName === "A") event.preventDefault();
      Promise.resolve(ACTIONS[el.dataset.act]?.(el, event)).catch((error) => { S.error = String(error.message || error); chrome(); });
    });
    document.addEventListener("change", (event) => {
      const el = event.target;
      if (el.id === "run") selectRun(el.value);
      else if (el.dataset.cmp) {
        S.cmp = el.checked ? [...S.cmp, el.dataset.cmp].slice(0, SLOTS - 1) : S.cmp.filter((id) => id !== el.dataset.cmp);
        if (!el.checked) delete S.colors[el.dataset.cmp];
        refresh(true);
      } else if (el.id === "audit-rollout") { S.sel = Number(el.value); S.seg = 0; render(); }
      else if (el.dataset.f === "group") { S.group = el.checked; render(); }
      else if (el.dataset.f === "breaks") { S.f.breaks = el.checked; S.sel = null; render(); }
      else if (el.dataset.f && el.tagName === "SELECT") { S.f[el.dataset.f] = el.value; S.sel = null; render(); }
    });
    document.addEventListener("input", (event) => {
      const el = event.target;
      const typed = el.id === "metric-filter" || (el.dataset.f && el.type === "text");
      if (!typed) return;
      if (el.id === "metric-filter") S.metricFilter = el.value;
      else { S.f[el.dataset.f] = el.value; S.sel = null; }
      const at = el.selectionStart, id = el.id, f = el.dataset.f;
      render();
      const again = id ? $(id) : document.querySelector(txt`input[data-f="${f}"]`);
      if (again) { again.focus(); again.setSelectionRange(at, at); }
    });
    const tip = $("tip");
    document.addEventListener("mousemove", (event) => {
      const el = event.target.closest?.("[data-t], [data-tip], svg[data-chart], svg[data-panel]");
      const step = el?.dataset.panel != null && !el.dataset.tip ? stepUnder(el, event) : null;  // one step, every panel
      let html = null;
      if (el?.dataset.t != null) html = tokenTip(Number(el.dataset.t));
      else if (el?.dataset.tip) html = esc(el.dataset.tip);
      else if (el?.dataset.panel != null) html = panelTip(el, step);
      else if (el) html = chartHover(el, event);
      for (const group of document.querySelectorAll("svg[data-chart] .hover")) {
        if (group.parentNode !== el) group.innerHTML = "";
      }
      if (step != null) crosshair(el, step);
      for (const panel of document.querySelectorAll("svg[data-panel]")) {
        if (panel !== el) crosshair(panel, step);
      }
      if (!html) { tip.hidden = true; return; }
      tip.innerHTML = html;
      tip.hidden = false;
      const box = tip.getBoundingClientRect();
      const x = Math.min(event.clientX + 14, window.innerWidth - box.width - 8);
      const y = event.clientY + 18 + box.height > window.innerHeight ? event.clientY - box.height - 10 : event.clientY + 18;
      tip.style.left = `${Math.max(x, 8)}px`;
      tip.style.top = `${Math.max(y, 8)}px`;
    });
    document.addEventListener("mouseleave", () => {  // the pointer left the page: no tooltip, no crosshair
      tip.hidden = true;
      for (const panel of document.querySelectorAll("svg[data-panel]")) crosshair(panel, null);
    });
    document.addEventListener("click", (event) => {
      const menu = $("compare");
      if (menu.open && !menu.contains(event.target)) menu.open = false;
    });
    // `toggle` does not bubble: it is caught on the way down. Record every fold's open state so refreshes keep it.
    document.addEventListener("toggle", (event) => {
      const el = event.target;
      const key = el?.dataset?.k;
      if (!key) return;
      if (key === "explorer") {
        if (el.open === S.explorer) return;
        S.explorer = el.open;
        render();
        return;
      }
      S.details[detailKey(key)] = Boolean(el.open);
    }, true);
    const flushPending = () => {
      if (S.pendingRender && !isSelectingText()) {
        S.pendingRender = false;
        render(true);
      }
    };
    document.addEventListener("selectionchange", flushPending);
    document.addEventListener("mouseup", flushPending);
    document.addEventListener("focusout", (event) => {
      const el = event.target;
      if (el?.tagName !== "SELECT" || !S.view?.staleSelect) return;
      S.blurred = el;
      try { render(true); } finally { S.blurred = null; }
    });
    window.addEventListener("hashchange", () => { readUrl(); refresh(true); });
    // A hidden tab stops polling; coming back refreshes at once.
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && S.auto && !BUNDLE) refresh(false, true);
      else chrome();
    });
    if (!BUNDLE) {
      setInterval(() => {
        if (!S.auto || document.hidden) return;
        S.countdown -= 1;
        if (S.countdown <= 0) refresh(false, true);
        else chrome();
      }, 1000);
    }
  }

  function start() {
    try {
      const theme = localStorage.getItem("mint-obs-theme");
      if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
    } catch (error) { /* no storage: follow the system */ }
    S.pins = loadPins();
    readUrl();
    listen();
    refresh(true);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
