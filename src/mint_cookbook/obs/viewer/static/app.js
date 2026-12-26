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
  const AUDIT_SORTS = [["max_abs_diff", "Max |\u0394logp| \u2193"], ["k3_kl", "Mean K3 KL \u2193"],
    ["mis_masked", "MIS masked \u2193"], ["recent", "Recent"]];
  const AUDIT_FILTERS = [["all", "All"], ["abs1", "|\u0394| \u2265 1"], ["abs3", "|\u0394| \u2265 3"],
    ["mis", "MIS masked"]];
  const CONTEXT_CHARS = 30;
  const DRIFT_MID = 1.0, DRIFT_HIGH = 3.0;
  const cellClass = (kind) => kind === "+" ? "pos" : kind === "0" ? "zero" : kind === "?" ? "nov" : kind === "x" ? "err" : "";
  const cellName = (kind) => kind === "+" ? "verdict, positive reward" : kind === "0" ? "verdict, reward 0 or less"
    : kind === "?" ? "no verdict" : kind === "x" ? "infrastructure failure" : "";
  const PHASES = [["rollout", "Rollout"], ["train", "Train"], ["publish", "Save / publish"]];
  const FLAGS = [["truncated", "truncated"], ["think_open", "think left open"], ["audited", "has a token audit"]];
  const STATUSES = ["verdict", "no_verdict", "infra_failure"];
  const SLOTS = 8, LIST_LIMIT = 500, GANTT_LIMIT = 3000, PIN_LIMIT = 48, CMP_SHOWN = 6;
  const PIN_KEY = "mint-obs-pins", EMA_KEY = "mint-obs-ema", EMA_DEFAULT = 0.6;
  // The six Overview panels share one geometry, so that one step sits at one x in all of them.
  const PW = 460, PH = 200, PL = 48, PR = 48, PT = 14, PB = 24, BAR_LABELS = 136;
  const PANEL_GEOM = { PW, PH, PL, PR, PT, PB, BAR_LABELS, yTicks: 4, xTicks: 7, barClip: 20, inModal: false };
  const ZOOM_PANEL_GEOM = { PW: 960, PH: 460, PL: 58, PR: 58, PT: 20, PB: 32, BAR_LABELS: 180, yTicks: 6, xTicks: 14, barClip: 30, inModal: true };
  const CHART_GEOM = { W: 320, H: 150, L: 44, R: 10, T: 8, B: 22, yTicks: 3, xTicks: 3, inModal: false };
  const ZOOM_CHART_GEOM = { W: 960, H: 440, L: 60, R: 24, T: 16, B: 30, yTicks: 6, xTicks: 14, inModal: true };
  const DASHES = ["6 4", "2 3", "10 3 2 3", "1 4", "8 2 2 2", "12 4", "4 2"];
  const statusBadge = (status, statusDetail) => `<span class="badge ${esc(status)}"` +
    `${statusDetail ? ` data-tip="${esc(statusDetail)}"` : ""}>${esc(status)}</span>`;
  const zoomButton = (zkind, zkey, zlabel) =>
    `<button class="zoom-btn" data-act="zoom" data-zkind="${esc(zkind)}" data-zkey="${esc(zkey)}" ` +
    `title="Zoom" aria-label="Zoom ${esc(zlabel)}">\u2922</button>`;
  const noFilter = () => ({ step: "", status: "", reward: "", tag: "", task: "", flag: "", breaks: false });

  // The offline export carries the API's answers in a JSON block; the live page fetches them.
  const bundleNode = $("bundle");
  const BUNDLE = bundleNode ? JSON.parse(bundleNode.textContent) : null;

  const S = {
    runs: [], run: null, cmp: [], tab: "overview", step: null, sel: null, seg: 0, mode: "weight", group: false,
    snap: bare(), index: bare(), auditIndex: bare(), auditLight: bare(), trace: bare(), detail: bare(), audit: bare(),
    colors: bare(), charts: bare(), panels: bare(), details: bare(), tabScroll: bare(),
    view: null, pendingRender: false, blurred: null, helpOpen: false, keyRaf: false, zoom: null,
    f: noFilter(), metricFilter: "", cmpExpanded: false, cmpQuery: "", gantt: "step", asyncGantt: "lifecycle",
    asyncWorkersExpanded: false, ema: false, emaWeight: EMA_DEFAULT, emaDragging: false, explorer: false, pins: [],
    auditStep: "", auditSort: "max_abs_diff", auditFilter: "all", outlierSort: "abs_diff",
    focusedToken: null, scrollToToken: false, autoFocusSpike: false, autoFocusSegSpike: false, tokenStats: null,
    scrollToChart: null, resetWinScroll: false,
    auto: true, countdown: REFRESH_S, lastOk: null, error: null, busy: false,
    refreshQueued: false, refreshForce: false, refreshFromAuto: true, token: null,
  };
  const toggleClass = (el, className, on) => {
    if (!el) return;
    const next = String(el.className || "").split(/\s+/).filter(Boolean).filter((c) => c !== className);
    if (on) next.push(className);
    el.className = next.join(" ");
  };
  const hideTip = () => {
    const tipNode = $("tip");
    if (tipNode) tipNode.hidden = true;
  };
  function centerInContainer(container, target) {
    if (!container || !target) return;
    const cBox = container.getBoundingClientRect?.();
    const tBox = target.getBoundingClientRect?.();
    if (cBox && tBox && isNum(cBox.height) && cBox.height > 0) {
      const relTop = (tBox.top - cBox.top) + (container.scrollTop || 0);
      const desired = relTop - (cBox.height - (tBox.height || 0)) / 2;
      const maxScroll = Math.max(0, (container.scrollHeight || 0) - cBox.height);
      container.scrollTop = Math.max(0, maxScroll > 0 ? Math.min(desired, maxScroll) : desired);
    } else if (isNum(target.offsetTop)) {
      container.scrollTop = Math.max(0, target.offsetTop - (container.clientHeight || 0) / 2);
    }
  }
  function centerXInContainer(container, target) {
    if (!container || !target) return;
    const cBox = container.getBoundingClientRect?.();
    const tBox = target.getBoundingClientRect?.();
    if (cBox && tBox && isNum(cBox.width) && cBox.width > 0) {
      const relLeft = (tBox.left - cBox.left) + (container.scrollLeft || 0);
      const desired = relLeft - (cBox.width - (tBox.width || 0)) / 2;
      const maxScroll = Math.max(0, (container.scrollWidth || 0) - cBox.width);
      container.scrollLeft = Math.max(0, maxScroll > 0 ? Math.min(desired, maxScroll) : desired);
    } else if (isNum(target.offsetLeft)) {
      container.scrollLeft = Math.max(0, target.offsetLeft - (container.clientWidth || 0) / 2);
    }
  }
  function syncAuditLayout(root) {
    const view = root?.matches?.('[data-view="audit"]') ? root : root?.querySelector?.('[data-view="audit"]');
    if (!view) return;
    const docStyle = document.documentElement?.style;
    if (!docStyle?.setProperty) return;
    const hdrEl = document.querySelector?.("header");
    const hdrH = Math.ceil(hdrEl?.getBoundingClientRect?.()?.height || 103);
    const stickyEl = view.querySelector(".audit-sticky");
    const stickyH = Math.ceil(stickyEl?.getBoundingClientRect?.()?.height || 136);
    const auditTop = hdrH + stickyH + 8;
    const gridTop = auditTop + 18;
    const vh = window.innerHeight || 869;
    const inspH = Math.ceil(view.querySelector('[data-part="a-inspector"]')?.getBoundingClientRect?.()?.height || 112);
    const statsH = Math.ceil(view.querySelector(".audit-stats")?.getBoundingClientRect?.()?.height || 24);
    const legendH = Math.ceil(view.querySelector(".audit-right .legend")?.getBoundingClientRect?.()?.height || 24);
    const tokensMax = Math.max(220, vh - gridTop - statsH - legendH - 36);
    const outliersMax = Math.max(180, vh - gridTop - inspH - 72);
    docStyle.setProperty("--hdr", txt`${hdrH}px`);
    docStyle.setProperty("--audit-top", txt`${auditTop}px`);
    docStyle.setProperty("--audit-tokens-h", txt`${tokensMax}px`);
    docStyle.setProperty("--audit-outliers-h", txt`${outliersMax}px`);
  }
  function keepInContainer(container, target) {
    if (!container || !target) return;
    const cBox = container.getBoundingClientRect?.();
    const tBox = target.getBoundingClientRect?.();
    if (!cBox || !tBox || !isNum(cBox.height) || cBox.height <= 0) return;
    const relTop = (tBox.top - cBox.top) + (container.scrollTop || 0);
    const relBot = relTop + (tBox.height || 0);
    const curTop = container.scrollTop || 0;
    const curBot = curTop + cBox.height;
    if (relTop < curTop) container.scrollTop = Math.max(0, relTop - 8);
    else if (relBot > curBot) container.scrollTop = Math.max(0, relBot - cBox.height + 8);
  }
  function scrollWindowToTwoTop(root) {
    const two = root?.querySelector?.(".two");
    const box = two?.getBoundingClientRect?.();
    if (box && isNum(box.top) && box.top < 110) {
      const targetY = Math.max(0, (window.scrollY || 0) + box.top - 115);
      window.scrollTo?.(window.scrollX || 0, targetY);
    }
  }
  function switchTab(nextTab, { resetScroll = false } = {}) {
    if (S.tab && S.tab !== nextTab) S.tabScroll[S.tab] = window.scrollY || 0;
    S.tab = TABS.some(([id]) => id === nextTab) ? nextTab : "overview";
    S.resetWinScroll = Boolean(resetScroll || S.tab === "audit");
    closeZoom(false);
    hideTip();
  }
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

  function compareAuditRollouts(a, b, sortBy) {
    if (sortBy === "recent") return (b.i || 0) - (a.i || 0);
    const sa = isObj(a.audit_summary) ? a.audit_summary : null;
    const sb = isObj(b.audit_summary) ? b.audit_summary : null;
    const pa = sa && isNum(sa[sortBy]) ? sa[sortBy] : null;
    const pb = sb && isNum(sb[sortBy]) ? sb[sortBy] : null;
    if (pa == null && pb == null) return (b.i || 0) - (a.i || 0);
    if (pa == null) return 1;
    if (pb == null) return -1;
    if (pb !== pa) return pb - pa;
    const tieKey = sortBy === "max_abs_diff" ? "k3_kl" : "max_abs_diff";
    const ta = sa && isNum(sa[tieKey]) ? sa[tieKey] : -1;
    const tb = sb && isNum(sb[tieKey]) ? sb[tieKey] : -1;
    if (tb !== ta) return tb - ta;
    return (b.i || 0) - (a.i || 0);
  }

  const isAuditBundled = (runId, i) => !BUNDLE || own(own(own(BUNDLE, "audit"), runId), String(i)) !== undefined;
  const intStepOf = (v) => isNum(v) && Number.isInteger(v) ? v : null;

  function filterRolloutsClient(payload, params) {
    const all = arr(payload?.rollouts);
    const auditedOnly = params.audited === "1" || params.audited === 1 || params.audited === true || params.audited === "true";
    const auditedPool = auditedOnly ? all.filter((r) => arr(r.audit).length > 0) : [...all];
    const steps = [...new Set(auditedPool.map((r) => intStepOf(r.step)).filter((s) => s != null))].sort((a, b) => a - b);
    const stepRaw = params.step != null ? String(params.step).trim() : "";
    let pool = stepRaw !== "" ? auditedPool.filter((r) => intStepOf(r.step) === Number(stepRaw)) : [...auditedPool];
    const sortBy = AUDIT_SORTS.some(([id]) => id === params.sort) ? params.sort : "recent";
    const prioritizeBundled = Boolean(BUNDLE && auditedOnly && params.run);
    pool.sort((a, b) => {
      if (prioritizeBundled) {
        const ba = isAuditBundled(params.run, a.i) ? 1 : 0;
        const bb = isAuditBundled(params.run, b.i) ? 1 : 0;
        if (bb !== ba) return bb - ba;
      }
      return compareAuditRollouts(a, b, sortBy);
    });
    const total = pool.length;
    const lim = params.limit != null && params.limit !== "" ? Math.max(0, Number(params.limit)) : LIST_LIMIT;
    const sliced = pool.slice(0, lim);
    const includeRaw = params.include_i != null ? String(params.include_i).trim() : "";
    if (includeRaw !== "") {
      const includeI = Number(includeRaw);
      if (!sliced.some((r) => r.i === includeI)) {
        const pinnedRow = auditedPool.find((r) => r.i === includeI);
        if (pinnedRow) sliced.push(pinnedRow);
      }
    }
    return { version: payload?.version, rollouts: sliced, total, steps };
  }

  async function api(route, params = {}) {
    if (BUNDLE) {
      if (route === "runs") return BUNDLE.runs;
      const perRun = own(own(BUNDLE, route), params.run);
      if (route === "rollouts" && perRun
        && (params.step != null || params.audited != null || params.sort != null || params.limit != null || params.include_i != null)) {
        return filterRolloutsClient(perRun, params);
      }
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
    if (S.busy) {
      S.refreshQueued = true;
      S.refreshForce = S.refreshForce || Boolean(force);
      S.refreshFromAuto = S.refreshFromAuto && Boolean(fromAuto);
      return;
    }
    S.busy = true;
    const startTab = S.tab, startRun = S.run, startAuditQ = txt`${S.auditStep}|${S.auditSort}|${S.sel ?? ""}`;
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
      const wantTrajAudit = !BUNDLE && S.f.flag === "audited";
      if (snap && S.tab === "trajectories"
        && (S.index[S.run]?.snap !== snap.version || (wantTrajAudit && !S.index[S.run]?.withAudit))) {
        const index = await api("rollouts", wantTrajAudit ? { run: S.run, include_audit: "1" } : { run: S.run });
        S.index[S.run] = { ...index, snap: snap.version, withAudit: wantTrajAudit };
        changed = true;
      }
      if (snap && S.tab === "audit") {
        const auditParams = { run: S.run, audited: "1", sort: S.auditSort };
        if (S.auditStep !== "") auditParams.step = S.auditStep;
        if (S.sel != null) auditParams.include_i = String(S.sel);
        const qKey = txt`${S.auditStep}|${S.auditSort}`;
        const curAuditIdx = S.auditIndex[S.run];
        const needInclude = S.sel != null && !arr(curAuditIdx?.rollouts).some((r) => r.i === S.sel);
        if (curAuditIdx?.snap !== snap.version || curAuditIdx?.qKey !== qKey || needInclude) {
          let fetched = await api("rollouts", auditParams);
          if (!Array.isArray(fetched.steps)) fetched = filterRolloutsClient(fetched, auditParams);
          S.auditIndex[S.run] = { ...fetched, snap: snap.version, qKey };
          changed = true;
        }
      }
      if (snap && S.tab === "timeline" && !hasAsyncTimeline(snap) && S.trace[S.run]?.events !== snap.num_events) {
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
    if (S.tab !== startTab || S.run !== startRun || txt`${S.auditStep}|${S.auditSort}|${S.sel ?? ""}` !== startAuditQ) {
      changed = true;
    }
    S.countdown = REFRESH_S;
    if (changed) render(fromAuto);
    else chrome();
    if (S.refreshQueued) {
      const nextForce = S.refreshForce;
      const nextAuto = S.refreshFromAuto;
      S.refreshQueued = false;
      S.refreshForce = false;
      S.refreshFromAuto = true;
      refresh(nextForce, nextAuto);
    }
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

  const clampEma = (v) => {
    const n = Number(v);
    if (!Number.isFinite(n)) return EMA_DEFAULT;
    return Math.round(Math.min(Math.max(n, 0), 0.99) * 100) / 100;
  };
  const emaValText = (w = S.emaWeight) => clampEma(w).toFixed(2);
  function emaPoints(raw, weight = S.emaWeight) {
    const w = clampEma(weight);
    if (w <= 0 || raw.length <= 2) return raw;
    const firstVal = raw[0][1];
    if (raw.every((p) => p[1] === firstVal)) return raw;
    const out = [];
    let last = 0;
    for (let i = 0; i < raw.length; i += 1) {
      last = last * w + (1 - w) * raw[i][1];
      out.push([raw[i][0], last / (1 - (w ** (i + 1)))]);
    }
    return out;
  }
  function loadEma() {
    try {
      const stored = JSON.parse(localStorage.getItem(EMA_KEY) || "null");
      if (isObj(stored)) {
        if (typeof stored.on === "boolean") S.ema = stored.on;
        if (stored.weight != null) S.emaWeight = clampEma(stored.weight);
      }
    } catch (error) { /* no storage: use defaults */ }
  }
  function saveEma() {
    try {
      localStorage.setItem(EMA_KEY, JSON.stringify({ on: Boolean(S.ema), weight: clampEma(S.emaWeight) }));
    } catch (error) { /* settings still hold for this page */ }
  }
  function emaControlHtml() {
    const active = S.ema && S.emaWeight > 0;
    const valText = emaValText(S.emaWeight);
    return `<span class="emactrl${active ? " on" : ""}" data-part="ema-ctrl">` +
      `<button class="btn mini" data-act="ema" aria-pressed="${S.ema ? "true" : "false"}" ` +
      `title="Draw the exponential moving average; the logged points stay as a faint line">EMA smoothing</button>` +
      `<input type="range" class="ema-range" data-role="ema-smooth" min="0" max="0.99" step="0.01" ` +
      `value="${esc(valText)}" aria-label="EMA smoothing weight" title="EMA smoothing weight (0 = raw, 0.99 = heavy)" />` +
      `<span class="ema-val" data-part="ema-val">${esc(valText)}</span></span>`;
  }
  const isEmaSliderActive = () => Boolean(S.emaDragging || document.activeElement?.dataset?.role === "ema-smooth");
  function patchEmaControls(sourceEl = null) {
    const valText = emaValText(S.emaWeight);
    const active = S.ema && S.emaWeight > 0;
    for (const ctrl of document.querySelectorAll('[data-part="ema-ctrl"]')) {
      toggleClass(ctrl, "on", active);
      const btn = ctrl.querySelector?.('button[data-act="ema"]');
      if (btn) btn.setAttribute("aria-pressed", S.ema ? "true" : "false");
      const rng = ctrl.querySelector?.('input[data-role="ema-smooth"]');
      if (rng && rng !== sourceEl) {
        if (rng.value !== valText) rng.value = valText;
        rng.setAttribute?.("value", valText);
      }
      const readout = ctrl.querySelector?.('[data-part="ema-val"]');
      if (readout && readout.textContent !== valText) readout.textContent = valText;
    }
  }

  // ----- URL state: #tab=..&run=..&cmp=..&step=..&i=..&seg=..&mode=..&ema=1&explorer=1 (a query string works
  // too). `step` is the locked step. `tab=metrics` is the old Metrics tab: the Overview with its explorer open.

  function readUrl(initial = false) {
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
    if (!initial || p.has("ema") || p.has("tab")) S.ema = p.get("ema") === "1";
    if (p.has("emaw")) S.emaWeight = clampEma(p.get("emaw"));
    if (p.get("run")) S.run = p.get("run");
    S.cmp = [...new Set(cmp)].filter((id) => id !== S.run).slice(0, SLOTS - 1);
    S.step = p.has("step") && /^\d+$/.test(p.get("step")) ? Number(p.get("step")) : null;
    if (p.has("astep")) S.auditStep = /^\d+$/.test(p.get("astep")) ? p.get("astep") : "";
    else if (S.tab === "audit" && S.step != null && !p.has("i")) S.auditStep = String(S.step);
    else S.auditStep = "";
    S.sel = p.has("i") && /^\d+$/.test(p.get("i")) ? Number(p.get("i")) : null;
    S.seg = p.has("seg") && /^\d+$/.test(p.get("seg")) ? Number(p.get("seg")) : 0;
    if (MODES.some(([id]) => id === p.get("mode"))) S.mode = p.get("mode");
    if (AUDIT_SORTS.some(([id]) => id === p.get("sort"))) S.auditSort = p.get("sort");
    S.focusedToken = p.has("pos") && /^\d+$/.test(p.get("pos")) ? Number(p.get("pos")) : null;
    S.scrollToToken = S.tab === "audit" && S.focusedToken != null;
    S.autoFocusSpike = false;
    if (p.get("group") === "1") S.group = true;
  }

  function writeUrl() {
    const p = new URLSearchParams();
    p.set("tab", S.tab);
    if (S.run) p.set("run", S.run);
    for (const id of S.cmp) p.append("cmp", id);
    if (S.step != null && S.tab !== "audit") p.set("step", S.step);
    if (S.sel != null && (S.tab === "trajectories" || S.tab === "audit")) p.set("i", S.sel);
    if (S.ema) p.set("ema", "1");
    if (S.ema && S.emaWeight !== EMA_DEFAULT) p.set("emaw", emaValText(S.emaWeight));
    if (S.explorer && S.tab === "overview") p.set("explorer", "1");
    if (S.tab === "audit") {
      if (S.auditStep !== "") p.set("astep", S.auditStep);
      p.set("seg", S.seg);
      p.set("mode", S.mode);
      if (S.auditSort && S.auditSort !== "max_abs_diff") p.set("sort", S.auditSort);
      if (S.focusedToken != null) p.set("pos", S.focusedToken);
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
    const others = sortedOtherRuns();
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
    if (active.id !== "metric-filter" && active.id !== "cmp-filter" && !active.dataset?.f) return null;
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
    if (!fromAuto) hideTip();
    chrome();
    const page = $("page");
    const snap = S.snap[S.run];
    const prevTab = S.view?.tab;
    if (S.view && S.view.run === S.run) {
      for (const node of page.querySelectorAll("details[data-k]")) {
        if (node.dataset.k !== "explorer") S.details[detailKey(node.dataset.k)] = Boolean(node.open);
      }
    }
    if (S.runs.length && snap) {
      if (S.tab === "trajectories" && patchTrajectories(page, snap, fromAuto)) {
        if (S.zoom) syncZoomModal(fromAuto);
        writeUrl();
        return;
      }
      if (S.tab === "audit" && patchAudit(page, snap, fromAuto)) {
        if (S.zoom) syncZoomModal(fromAuto);
        writeUrl();
        return;
      }
      if (fromAuto && S.tab === "overview" && S.view && S.view.tab === "overview" && S.view.run === S.run
        && isEmaSliderActive()) {
        patchEmaControls(document.activeElement?.dataset?.role === "ema-smooth" ? document.activeElement : null);
        patchOverviewChartsOnly(snap);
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
      if (S.zoom) syncZoomModal(fromAuto);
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
      if (S.resetWinScroll) {
        S.resetWinScroll = false;
        window.scrollTo?.(0, 0);
      } else if (prevTab && prevTab !== S.tab) {
        const savedY = own(S.tabScroll, S.tab);
        window.scrollTo?.(0, isNum(savedY) ? savedY : 0);
      }
      if (S.tab === "trajectories") {
        keepInContainer(page.querySelector('[data-scroll="tlist"]'), page.querySelector(".tlist [aria-current='true']"));
        if (!scroll.cols) page.querySelector(".traj.sel")?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
      }
      if (S.tab === "timeline") {
        centerXInContainer(page.querySelector(".step-axis"), page.querySelector('.step-axis .step-segment[aria-current="true"]'));
      }
      if (S.tab === "overview" && S.scrollToChart) {
        const wantedChart = S.scrollToChart;
        S.scrollToChart = null;
        const chartEl = page.querySelector(txt`.explorer svg[data-chart="${wantedChart}"]`)?.closest?.(".chart")
          || page.querySelector(".explorer .chart") || page.querySelector(".explorer");
        chartEl?.scrollIntoView?.({ behavior: "smooth", block: "center" });
      }
      if (S.tab === "audit") {
        syncAuditLayout(page);
        if (S.scrollToToken && S.focusedToken != null) scrollFocusedToken(page);
      }
    }
    if (S.helpOpen) syncHelpModal();
    if (S.zoom) syncZoomModal(fromAuto);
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

  function overviewPanelsHtml(snap) {
    const ov = isObj(snap?.overview) ? snap.overview : {};
    const ctx = overviewContext(ov);
    return arr(ov.panels).filter(isObj).map((panel) => panelBox(panel, ctx)).join("");
  }

  function patchOverviewChartsOnly(snap) {
    const page = $("page");
    if (page && snap && S.tab === "overview") {
      S.charts = bare();
      S.panels = bare();
      const panelsEl = page.querySelector?.('[data-part="ov-panels"]');
      if (panelsEl) panelsEl.innerHTML = overviewPanelsHtml(snap);
      const pinnedEl = page.querySelector?.('[data-part="ov-pinned"]');
      if (pinnedEl) pinnedEl.innerHTML = pinned();
      if (S.explorer) {
        const expEl = page.querySelector?.('[data-part="ov-explorer"]');
        if (expEl) {
          const focusSaved = captureFocus(page);
          expEl.innerHTML = explorerBody(snap);
          restoreFocus(page, focusSaved);
        }
      }
      if (S.view && S.view.tab === "overview" && S.view.run === S.run) S.view.html = null;
    }
    if (S.zoom && zoomModalEl && !zoomModalEl.hidden) {
      const bodyEl = zoomModalEl.querySelector?.('[data-part="zoom-body"]');
      const nextBody = zoomModalBodyHtml();
      if (bodyEl && nextBody) bodyEl.innerHTML = nextBody;
      if (S.zoom.hoverStep != null) {
        const modalSvg = zoomModalEl.querySelector?.("svg[data-panel], svg[data-chart]");
        if (modalSvg?.dataset?.panel != null) crosshair(modalSvg, S.zoom.hoverStep);
        else if (modalSvg?.dataset?.chart != null) chartHover(modalSvg, null, S.zoom.hoverStep);
      }
    }
  }

  function overview(snap) {
    const ov = isObj(snap.overview) ? snap.overview : {};
    const ctx = overviewContext(ov);
    const panels = arr(ov.panels).filter(isObj).map((panel) => panelBox(panel, ctx)).join("");
    return runHead(snap) + overviewBar(snap, ctx) + diagnostics(snap, ov) + kpiCards(ov, snap) +
      `<div class="panels" data-part="ov-panels">${panels}</div><div id="pinned" data-part="ov-pinned">${pinned()}</div>` +
      explorer(snap) + checkpoints(snap, ov);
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

  function sortedOtherRuns() {
    const cmpSet = new Set(S.cmp);
    const parseTs = (raw) => {
      if (typeof raw === "string" && raw) {
        const parsed = Date.parse(raw);
        if (Number.isFinite(parsed)) return parsed / 1000;
      }
      return -Infinity;
    };
    return S.runs.filter((run) => run.id !== S.run).sort((a, b) => {
      const ac = cmpSet.has(a.id) ? 1 : 0, bc = cmpSet.has(b.id) ? 1 : 0;
      if (bc !== ac) return bc - ac;
      const ar = a.status === "running" ? 1 : 0, br = b.status === "running" ? 1 : 0;
      if (br !== ar) return br - ar;
      if (!ar) {
        const au = isNum(a.updated_at) ? a.updated_at : parseTs(a.started_at);
        const bu = isNum(b.updated_at) ? b.updated_at : parseTs(b.started_at);
        if (bu !== au) return bu - au;
      }
      const aStart = parseTs(a.started_at), bStart = parseTs(b.started_at);
      if (bStart !== aStart) return bStart - aStart;
      const as = String(a.started_at || ""), bs = String(b.started_at || "");
      if (bs !== as) return bs > as ? 1 : -1;
      return String(a.id).localeCompare(String(b.id));
    });
  }

  function overviewBar(snap, ctx) {
    const others = sortedOtherRuns();
    const expanded = Boolean(S.cmpExpanded && others.length > CMP_SHOWN);
    const cmpQ = expanded && others.length > 8 ? S.cmpQuery.trim().toLowerCase() : "";
    const shown = expanded
      ? (cmpQ ? others.filter((run) => String(run.id).toLowerCase().includes(cmpQ)) : others)
      : others.slice(0, CMP_SHOWN);
    const boxes = shown.map((run) => `<label><input type="checkbox" data-cmp="${esc(run.id)}"` +
      `${S.cmp.includes(run.id) ? " checked" : ""} />${dashSwatch(S.cmp.indexOf(run.id))}` +
      `<span class="mono">${esc(run.id)}</span>${run.status === "running" ? `<span class="cmp-live" title="running">\u25cf</span>` : ""}</label>`).join("");
    const filterBox = expanded && others.length > 8
      ? `<input type="search" id="cmp-filter" class="cmp-filter" placeholder="Filter runs\u2026" ` +
        `value="${esc(S.cmpQuery)}" aria-label="Filter overlay runs" />`
      : "";
    const emptyMatch = expanded && cmpQ && !shown.length ? `<span class="small">No runs match</span>` : "";
    const moreBtn = others.length > CMP_SHOWN
      ? `<button class="cmp-more" data-act="toggle-cmpset" aria-expanded="${expanded ? "true" : "false"}">` +
        `${expanded ? "Show less" : `+${others.length - CMP_SHOWN} more`}</button>`
      : "";
    const compare = others.length
      ? `<span class="cmpset${expanded ? " expanded" : ""}"><span class="k">Overlay</span>${filterBox}${boxes}${emptyMatch}${moreBtn}</span>`
      : "";
    const latest = ctx.steps.length ? ctx.steps[ctx.steps.length - 1] : null;
    const locked = S.step != null;
    const at = locked ? S.step : latest;
    const jump = at == null ? "" : ["trajectories", "audit", "timeline"].map((tab) =>
      `<button class="btn mini" data-act="goto" data-tab="${esc(tab)}" data-step="${esc(at)}">${esc(tabLabel(tab))} \u2192</button>`).join("");
    return `<div class="ovbar">${compare}${emaControlHtml()}` +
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

  function worstMismatchStep(snap, fallback) {
    const diag = arr(snap?.diagnostics).find((d) => isObj(d) && d.rule === "train_infer_mismatch" && isNum(d.drill?.step));
    if (diag) return diag.drill.step;
    for (const name of ["train_infer_mismatch/max_abs_logp_diff", "train_infer_mismatch/k3_kl", "rollout_corr/k3_kl"]) {
      const series = pts(own(snap?.metrics?.series, name));
      if (series.length) {
        return series.reduce((best, pt) => pt[1] > best[1] ? pt : best, series[0])[0];
      }
    }
    return isNum(fallback) ? fallback : null;
  }

  function kpiCards(ov, snap) {
    const canDrillDrift = runHasAudit();
    return `<div class="cards">${arr(ov.kpis).filter(isObj).map((card) => {
      const facets = arr(card.subs).filter(isObj).map((sub) =>
        `<span class="${level(sub.level)}">${esc(sub.label)} <b>${fmt(sub.value, sub.unit)}</b></span>`).join("");
      const since = isNum(card.delta) && card.delta_from != null;
      const drillStep = card.key === "drift" && canDrillDrift ? worstMismatchStep(snap, card.step) : null;
      const clickAttr = drillStep != null
        ? ` data-act="drillcard" data-step="${esc(drillStep)}" tabindex="0" role="button" title="Click to inspect worst mismatch token at step ${esc(drillStep)} in Token Audit"`
        : "";
      return `<div class="card ${level(card.level)}${drillStep != null ? " clickable" : ""}"${clickAttr}><div class="clabel" title="${esc(card.label)}"><span title="${esc(card.label)}"><span>${esc(card.label)}</span></span>` +
        `${card.badge ? `<span class="badge info">${esc(card.badge)}</span>` : ""}<span class="grow"></span>` +
        `${card.step != null ? `<span class="csub">${since ? `step ${esc(card.delta_from)} \u2192 ` : "step "}${esc(card.step)}</span>` : ""}</div>` +
        `<div class="cnum">${fmt(card.value, card.unit)}` +
        `${since ? `<em class="${card.delta > 0 ? "up" : card.delta < 0 ? "down" : ""}">${signed(card.delta, card.unit)}</em>` : ""}</div>` +
        `${facets ? `<div class="csubs">${facets}</div>` : ""}${card.note ? `<div class="cnote" title="${esc(card.note)}">${esc(card.note)}</div>` : ""}</div>`;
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

  function yScale(axis, values, yTop = PT, yHeight = PH, yBottom = PB, targetTicks = 4) {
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
    let step = tickStep(lo / per, hi / per, targetTicks) * per;
    lo = snapZero(Math.floor(lo / step + 1e-9) * step, step);
    hi = snapZero(Math.ceil(hi / step - 1e-9) * step, step);
    if (axis.unit === "secs" && secPer(hi) !== per) {
      per = secPer(hi);
      step = tickStep(rawLo / per, Math.max(rawHi, hi) / per, targetTicks) * per;
      lo = snapZero(Math.floor(rawLo / step + 1e-9) * step, step);
      hi = snapZero(Math.ceil(rawHi / step - 1e-9) * step, step);
    }
    if (lo > rawLo) lo = snapZero(lo - step, step);
    if (hi < rawHi) hi = snapZero(hi + step, step);
    if (!(hi > lo) || !Number.isFinite(hi - lo)) {
      const bump = Math.max(step, Math.abs(rawLo) * 1e-6, 1e-9);
      lo = rawLo - bump;
      hi = rawHi + bump;
      step = (hi - lo) / targetTicks;
    }
    const count = Math.round((hi - lo) / step);
    const maxStops = Math.max(10, targetTicks * 2 + 2);
    const stops = count >= 1 && count <= maxStops
      ? Array.from({ length: count + 1 }, (_, i) => snapZero(lo + i * step, step))
      : ticksOf(lo, hi, axis.unit, per, targetTicks);
    const span = hi - lo;
    const Y = (v) => {
      const t = Math.min(Math.max((v - lo) / span, 0), 1);
      return yTop + (1 - t) * (yHeight - yTop - yBottom);
    };
    return { lo, hi, per, ticks: stops, Y };
  }

  // Where an axis draws its lines. Seconds are cut in whole minutes or hours once they are read as such.
  function ticksOf(lo, hi, unit, per = unit !== "secs" ? 1 : secPer(hi), count = 4) {
    const step = tickStep(lo / per, hi / per, count) * per;
    return ticksFor(lo / per, hi / per, count).map((v) => snapZero(v * per, step));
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

  const runHasAudit = () => {
    const ta = own(S.snap[S.run]?.files, "token_audit");
    return isObj(ta) && ((isNum(ta.rows) && ta.rows > 0) || (isNum(ta.bytes) && ta.bytes > 0));
  };

  const sameSeries = (a, b) => isObj(a) && isObj(b) && a.key === b.key
    && (a.metric == null || b.metric == null || a.metric === b.metric)
    && (a.label == null || b.label == null || a.label === b.label);
  const seriesId = (line) => JSON.stringify([line?.key ?? "", line?.metric ?? "", line?.label ?? ""]);

  const extraSeriesColor = (line, usedColors) => {
    const ownTone = tone(line.color);
    if (!usedColors.has(ownTone)) return ownTone;
    for (const candidate of [6, 5, 7, 4, 3, 8, 1, 2]) {
      if (!usedColors.has(candidate)) return candidate;
    }
    return ownTone;
  };

  function unmatchedSeries(series, others) {
    const used = new Set(series.map((line) => tone(line.color)));
    const groups = new Map();
    for (const other of others) {
      for (const line of arr(other.panel.series).filter(isObj)) {
        if (series.some((mine) => sameSeries(mine, line))) continue;
        const sig = txt`${line.key ?? ""}\0${line.metric ?? ""}\0${line.label ?? ""}`;
        let entry = groups.get(sig);
        if (!entry) {
          const color = extraSeriesColor(line, used);
          used.add(color);
          entry = { key: line.key, metric: line.metric, label: line.label, unit: line.unit, axis: line.axis, color, items: [] };
          groups.set(sig, entry);
        }
        entry.items.push({ other, line });
      }
    }
    return [...groups.values()];
  }

  function panelBox(panel, ctx) {
    const series = arr(panel.series).filter(isObj);
    const stackOverlays = panel.kind === "stack" ? arr(panel.extraLines).filter(isObj) : [];
    const others = !panel.compare ? [] : ctx.ids.map((id, at) => ({
      id, at, panel: arr(S.snap[id].overview.panels).find((other) => isObj(other) && other.key === panel.key),
    })).filter((other) => isObj(other.panel));
    const extraLines = panel.kind === "lines" ? unmatchedSeries(series, others) : [];
    const twoAxes = isObj(panel.axes) && isObj(panel.axes.right);
    const isEmpty = Boolean(panel.empty || (!series.length && !stackOverlays.length) || !ctx.steps.length
      || (panel.kind === "bars" && !series.some((line) => pts(line.points).length)));
    const legend = [...series, ...stackOverlays, ...extraLines].map((line) => `<span><i class="c${tone(line.color)}"></i>${esc(line.label)}` +
      `${twoAxes && line.axis === "right" ? `<span class="k"> \u2192</span>` : ""}</span>`).join("");
    const badges = arr(panel.badges).map((badge) => `<span class="badge info">${esc(badge)}</span>`).join("");
    const zoomBtn = isEmpty ? "" : zoomButton("panel", String(panel.key), panel.title);
    const head = `<div class="phead"><h3>${esc(panel.title)}</h3>${badges}` +
      `${panel.kind === "bars" ? "" : `<div class="legend">${legend}</div>`}${zoomBtn}</div>`;  // a bar carries its own label
    const drillHint = panel.key === "drift"
      ? (runHasAudit() ? "Click point to inspect worst token in Token Audit" : "No token-level audit data in this run")
      : "";
    const noteText = panel.note && drillHint ? txt`${panel.note} \u00b7 ${drillHint}` : panel.note || drillHint;
    const note = noteText ? `<div class="pnote" title="${esc(noteText)}">${esc(noteText)}</div>` : "";
    if (isEmpty) {
      return `<section class="panel">${head}<div class="pempty">${esc(panel.empty || "Nothing was logged for this panel yet.")}</div></section>`;
    }
    const figure = panel.kind === "bars" ? barsSvg(panel, series, others) : plotSvg(panel, series, others, ctx, extraLines);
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
    const raw = pts(line.points);
    const smooth = S.ema && S.emaWeight > 0 && raw.length > 2 ? emaPoints(raw, S.emaWeight) : null;
    const shown = smooth ? [...raw, ...smooth] : raw;
    return shown.map((p) => p[1]);
  }

  const isZoomSvg = (svg) => Boolean(svg?.dataset?.zoom === "1" || svg?.closest?.("#zoom-modal"));
  const panelModelOf = (svg) => isZoomSvg(svg)
    ? (S.zoom?.model?.kind === "panel" ? S.zoom.model : null)
    : S.panels[svg.dataset.panel];
  const chartModelOf = (svg) => isZoomSvg(svg)
    ? (S.zoom?.model?.kind === "chart" ? S.zoom.model : null)
    : S.charts[svg.dataset.chart];

  // Lines on one or two value axes, or one stacked bar per step. The x axis is the step, shared by every panel.
  function plotSvg(panel, series, others, ctx, extraLines = [], geom = PANEL_GEOM, hidden = null) {
    const cfg = geom || PANEL_GEOM;
    const gW = Number(cfg.PW), gH = Number(cfg.PH), gL = Number(cfg.PL), gR = Number(cfg.PR), gT = Number(cfg.PT), gB = Number(cfg.PB);
    const yTickCount = Number(cfg.yTicks || 4), xTickCount = Number(cfg.xTicks || 7), inModal = Boolean(cfg.inModal);
    const stacked = panel.kind === "stack";
    const axes = isObj(panel.axes) ? panel.axes : {};
    const right = (line) => isObj(line) && line.axis === "right";
    const refs = arr(panel.refs).filter((ref) => isObj(ref) && isNum(ref.value));
    // One rule says which axis a line is on, for the scale and for the drawing alike: this run's panel
    // decides. A line overlaid from another run goes where this run's matching series is (or the same-key
    // same-unit axis when two runs use different metrics for eval_score), and a panel without a right
    // axis has everything on the left, whatever the other run's panel says.
    const hasRight = isObj(axes.right);
    const twinOf = (line) => series.find((mine) => sameSeries(mine, line))
      || extraLines.find((extra) => sameSeries(extra, line)) || line;
    const axisTwinOf = (line) => series.find((mine) => sameSeries(mine, line))
      || series.find((mine) => mine.key === line.key && mine.unit === line.unit) || line;
    const onRight = (line) => hasRight && right(axisTwinOf(line));
    const stackOverlays = stacked ? arr(panel.extraLines).filter(isObj) : [];
    const visSeries = hidden && hidden.size ? series.filter((line) => !hidden.has(seriesId(line))) : series;
    const visStackOverlays = hidden && hidden.size
      ? stackOverlays.filter((line) => !hidden.has(seriesId(line)))
      : stackOverlays;
    const visExtra = hidden && hidden.size ? extraLines.filter((extra) => !hidden.has(seriesId(extra))) : extraLines;
    const isLineVisible = (line) => !hidden || !hidden.size || !hidden.has(seriesId(twinOf(line)));
    if (hidden && hidden.size && !visSeries.length && !visExtra.length && !visStackOverlays.length) {
      if (inModal && S.zoom) S.zoom.model = null;
      return `<svg viewBox="0 0 ${gW} ${gH}" data-panel="${esc(panel.key)}"${inModal ? ' data-zoom="1"' : ""} role="img" ` +
        `aria-label="${esc(panel.title)} by step"><text class="zempty-msg" x="${(gW / 2).toFixed(1)}" y="${(gH / 2).toFixed(1)}" ` +
        `text-anchor="middle">All series hidden \u2014 click a legend item to show.</text></svg>`;
    }
    const valuesOn = (side) => stacked
      ? (side ? [] : [
          ...stackTotals(visSeries),
          ...visStackOverlays.flatMap(lineValues),
          ...refs.filter((ref) => !(hasRight && right(ref))).map((ref) => ref.value),
        ])
      : [
          ...visSeries.filter((line) => onRight(line) === side).flatMap(lineValues),
          ...others.flatMap((other) => arr(other.panel.series)
            .filter((line) => isObj(line) && isLineVisible(line) && onRight(line) === side).flatMap(lineValues)),
          ...refs.filter((ref) => (hasRight && right(ref)) === side).map((ref) => ref.value)];
    const leftScale = yScale(isObj(axes.left) ? axes.left : {}, valuesOn(false), gT, gH, gB, yTickCount);
    const rightScale = hasRight ? yScale(axes.right, valuesOn(true), gT, gH, gB, yTickCount) : null;
    const scaleOf = (line) => onRight(line) ? rightScale : leftScale;
    const X = (v) => gL + (v - ctx.x0) / (ctx.x1 - ctx.x0) * (gW - gL - gR);
    const path = (points, Y) => points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
    const leftUnit = isObj(axes.left) ? axes.left.unit : "num";
    const leftLabels = tickLabels(leftScale.ticks, leftUnit, leftScale.per);
    const rightLabels = rightScale ? tickLabels(rightScale.ticks, axes.right.unit, rightScale.per) : [];
    const grid = leftScale.ticks.map((v, i) =>
      `<line class="pgrid" x1="${gL}" x2="${gW - gR}" y1="${leftScale.Y(v).toFixed(1)}" y2="${leftScale.Y(v).toFixed(1)}"/>` +
      `<text class="paxis" x="${gL - 6}" y="${(leftScale.Y(v) + 3.5).toFixed(1)}" text-anchor="end">${esc(leftLabels[i])}</text>`).join("") +
      (rightScale ? rightScale.ticks.map((v, i) =>
        `<text class="paxis" x="${gW - gR + 6}" y="${(rightScale.Y(v) + 3.5).toFixed(1)}">${esc(rightLabels[i])}</text>`).join("") : "");
    const first = ctx.steps[0], last = ctx.steps[ctx.steps.length - 1];
    const ticked = ctx.steps.length <= xTickCount + 1 ? ctx.steps
      : ticksFor(first, last, xTickCount).filter((v) => Number.isInteger(v) && v >= first && v <= last);
    const stepAxis = ticked.map((v) => `<text class="paxis" x="${X(v).toFixed(1)}" y="${gH - 7}" text-anchor="middle">${esc(v)}</text>`).join("") +
      `<line class="pgrid base" x1="${gL}" x2="${gW - gR}" y1="${gH - gB}" y2="${gH - gB}"/>`;
    const marks = [];
    if (stacked) {
      const own = [...new Set(visSeries.flatMap((line) => pts(line.points).map((p) => p[0])))].sort((a, b) => a - b);
      const gap = own.slice(1).reduce((least, step, i) => Math.min(least, step - own[i]), Infinity);
      const width = Math.max(1, Math.min(inModal ? 48 : 34, (gW - gL - gR) * (Number.isFinite(gap) ? gap : 1) / (ctx.x1 - ctx.x0) * 0.74));
      const lookups = visSeries.map((line) => new Map(pts(line.points)));
      for (const step of own) {
        let base = 0;
        visSeries.forEach((line, at) => {
          const value = lookups[at].get(step);
          if (!isNum(value) || value <= 0) return;
          const top = leftScale.Y(base + value), bottom = leftScale.Y(base);
          marks.push(`<rect class="pfill c${tone(line.color)}" x="${(X(step) - width / 2).toFixed(1)}" y="${top.toFixed(1)}" ` +
            `width="${width.toFixed(1)}" height="${Math.max(bottom - top, 0).toFixed(1)}"/>`);
          base += value;
        });
      }
      visStackOverlays.forEach((line, at) => {
        const raw = pts(line.points), Y = leftScale.Y;
        const smoothed = S.ema && S.emaWeight > 0 && raw.length > 2;
        const smooth = smoothed ? emaPoints(raw, S.emaWeight) : raw;
        if (raw.length === 1) {
          const x = X(raw[0][0]), y = Y(raw[0][1]);
          const ty = y < gT + 14 ? y + 16 : y > gH - gB - 20 ? y - 9 : y + (at % 2 ? 17 : -9);
          marks.push(`<circle class="pdot c${tone(line.color)}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${inModal ? 5.5 : 4.5}"/>` +
            `<text class="pval" x="${x.toFixed(1)}" y="${ty.toFixed(1)}" text-anchor="middle">${fmt(raw[0][1], line.unit)}</text>`);
          return;
        }
        if (raw.length) {
          if (smoothed) marks.push(`<path class="pline faint c${tone(line.color)}" d="${path(raw, Y)}"/>`);
          marks.push(`<path class="pline c${tone(line.color)}" d="${path(smoothed ? smooth : raw, Y)}"/>`);
          if (raw.length <= (inModal ? 24 : 16)) {
            marks.push(raw.map((p) => `<circle class="pmark c${tone(line.color)}" cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${inModal ? 3 : 2.4}"/>`).join(""));
          }
        }
      });
    } else {
      for (const other of others) {
        for (const line of arr(other.panel.series).filter((entry) => isObj(entry) && isLineVisible(entry))) {
          const twin = twinOf(line), raw = pts(line.points);
          const smooth = S.ema && S.emaWeight > 0 && raw.length > 2 ? emaPoints(raw, S.emaWeight) : null;
          const shown = smooth || raw, Y = scaleOf(line).Y;
          if (shown.length === 1) {
            marks.push(`<circle class="pring c${tone(twin.color)}" cx="${X(shown[0][0]).toFixed(1)}" cy="${Y(shown[0][1]).toFixed(1)}" r="${inModal ? 5.5 : 4.5}"/>`);
          } else if (shown.length) {
            marks.push(`<path class="pline cmp c${tone(twin.color)}" stroke-dasharray="${esc(DASHES[other.at % DASHES.length])}" d="${path(shown, Y)}"/>`);
          }
        }
      }
      visSeries.forEach((line, at) => {
        const raw = pts(line.points), Y = scaleOf(line).Y;
        const smoothed = S.ema && S.emaWeight > 0 && raw.length > 2;
        const smooth = smoothed ? emaPoints(raw, S.emaWeight) : raw;
        if (raw.length === 1) {  // one point is a dot with its value written next to it, never an empty canvas
          const x = X(raw[0][0]), y = Y(raw[0][1]);
          const ty = y < gT + 14 ? y + 16 : y > gH - gB - 20 ? y - 9 : y + (at % 2 ? 17 : -9);
          marks.push(`<circle class="pdot c${tone(line.color)}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${inModal ? 6 : 5}"/>` +
            `<text class="pval" x="${x.toFixed(1)}" y="${ty.toFixed(1)}" text-anchor="middle">${fmt(raw[0][1], line.unit)}</text>`);
          return;
        }
        if (smoothed) marks.push(`<path class="pline faint c${tone(line.color)}" d="${path(raw, Y)}"/>`);
        marks.push(`<path class="pline c${tone(line.color)}" d="${path(smoothed ? smooth : raw, Y)}"/>`);
        if (raw.length <= (inModal ? 24 : 16)) {
          marks.push(raw.map((p) => `<circle class="pmark c${tone(line.color)}" cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${inModal ? 3 : 2.4}"/>`).join(""));
        }
      });
    }
    const limits = refs.map((ref) => {
      const y = (hasRight && right(ref) ? rightScale : leftScale).Y(ref.value);
      return `<line class="pref ${level(ref.level)}" x1="${gL}" x2="${gW - gR}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}"/>` +
        `<text class="preflabel ${level(ref.level)}" x="${gW - gR - 4}" y="${(y - 3).toFixed(1)}" text-anchor="end">${esc(ref.label)}</text>`;
    }).join("");
    const panelModel = { kind: "panel", panel, series: visSeries, stackOverlays: visStackOverlays, others, extraLines: visExtra, ctx, scaleOf, geom: cfg };
    if (inModal) {
      if (S.zoom) S.zoom.model = panelModel;
    } else {
      S.panels[String(panel.key)] = panelModel;
    }
    const drillable = panel.key === "drift" && runHasAudit();
    const drillAttr = drillable ? ' data-drill="audit"' : "";
    const zoomAttr = !inModal && !drillable ? ' data-zoomable="1"' : "";
    const modalAttr = inModal ? ' data-zoom="1"' : "";
    return `<svg viewBox="0 0 ${gW} ${gH}" data-panel="${esc(panel.key)}"${drillAttr}${zoomAttr}${modalAttr} role="img" ` +
      `aria-label="${esc(panel.title)} by step">${grid}${stepAxis}${limits}${marks.join("")}<g class="hover"></g></svg>`;
  }

  // The point of another run's matching series: at `step` when it has one, else its newest.
  const twinPoint = (other, line, step) => {
    const twin = arr(other.panel.series).find((candidate) => sameSeries(line, candidate));
    const points = twin ? pts(twin.points) : [];
    return points.find((p) => p[0] === step) || points.at(-1) || null;
  };

  // One evaluation: a bar per series, written out, in place of lines that would hold a single point each.
  function barsSvg(panel, series, others, geom = PANEL_GEOM, hidden = null) {
    const cfg = geom || PANEL_GEOM;
    const gW = Number(cfg.PW), gH = Number(cfg.PH), gBarL = Number(cfg.BAR_LABELS), gR = Number(cfg.PR), gT = Number(cfg.PT), gB = Number(cfg.PB);
    const yTickCount = Number(cfg.yTicks || 4), barClip = Number(cfg.barClip || 20), inModal = Boolean(cfg.inModal);
    const axis = isObj(panel.axes) && isObj(panel.axes.left) ? panel.axes.left : {};
    const visSeries = hidden && hidden.size ? series.filter((line) => !hidden.has(seriesId(line))) : series;
    if (hidden && hidden.size && !visSeries.length) {
      if (inModal && S.zoom) S.zoom.model = null;
      return `<svg viewBox="0 0 ${gW} ${gH}" data-panel="${esc(panel.key)}"${inModal ? ' data-zoom="1"' : ""} role="img" ` +
        `aria-label="${esc(panel.title)}"><text class="zempty-msg" x="${(gW / 2).toFixed(1)}" y="${(gH / 2).toFixed(1)}" ` +
        `text-anchor="middle">All series hidden \u2014 click a legend item to show.</text></svg>`;
    }
    const rows = visSeries.map((line) => ({ line, point: pts(line.points).at(-1) })).filter((row) => row.point);
    if (!rows.length) return `<div class="pempty">Nothing was logged for this panel yet.</div>`;
    const step = rows[0].point[0];
    const values = [...rows.map((row) => row.point[1]), ...others.flatMap((other) => rows.map((row) => twinPoint(other, row.line, step))
      .filter(Boolean).map((p) => p[1]))];
    const lo = Math.min(0, ...values), hi = Math.max(isNum(axis.max) ? axis.max : 0, ...values, lo + 1e-9);
    const X = (v) => gBarL + (v - lo) / (hi - lo) * (gW - gBarL - gR);
    const band = Math.min(inModal ? 54 : 40, (gH - gT - gB) / rows.length), thick = band * (others.length ? 0.4 : 0.6);
    const bars = rows.map((row, at) => {
      const top = gT + at * band + (band - thick * (others.length ? 2 : 1)) / 2, value = row.point[1];
      const twins = others.map((other) => ({ other, point: twinPoint(other, row.line, step) })).filter((twin) => twin.point).slice(0, 1);
      const rival = twins.map((twin) => `<rect class="pfill cmp c${tone(row.line.color)}" x="${X(Math.min(twin.point[1], 0)).toFixed(1)}" ` +
        `y="${(top + thick).toFixed(1)}" width="${Math.max(Math.abs(X(twin.point[1]) - X(0)), 1).toFixed(1)}" height="${thick.toFixed(1)}" ` +
        `data-tip="${esc(txt`${row.line.label}\n${twin.other.id} \u00b7 step ${twin.point[0]}: ${fmt(twin.point[1], row.line.unit)}`)}"/>` +
        `<text class="pval dim" x="${(X(Math.max(twin.point[1], 0)) + 6).toFixed(1)}" y="${(top + thick * 1.5 + 4).toFixed(1)}">${fmt(twin.point[1], row.line.unit)}</text>`).join("");
      return `<text class="plabel" x="${gBarL - 8}" y="${(top + thick / 2 + 4).toFixed(1)}" text-anchor="end">${esc(clip(row.line.label, barClip))}</text>` +
        `<rect class="pfill c${tone(row.line.color)}" x="${X(Math.min(value, 0)).toFixed(1)}" y="${top.toFixed(1)}" ` +
        `width="${Math.max(Math.abs(X(value) - X(0)), 1).toFixed(1)}" height="${thick.toFixed(1)}" ` +
        `data-tip="${esc(txt`${row.line.label}\nstep ${row.point[0]}: ${fmt(value, row.line.unit)}`)}"/>` +
        `<text class="pval" x="${(X(Math.max(value, 0)) + 6).toFixed(1)}" y="${(top + thick / 2 + 4).toFixed(1)}">${fmt(value, row.line.unit)}</text>${rival}`;
    }).join("");
    const barPer = axis.unit !== "secs" ? 1 : secPer(hi);
    const barTicks = ticksOf(lo, hi, axis.unit, barPer, yTickCount);
    const barLabels = tickLabels(barTicks, axis.unit, barPer);
    const scale = barTicks.map((v, i) => `<line class="pgrid" x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="${gT}" y2="${gH - gB}"/>` +
      `<text class="paxis" x="${X(v).toFixed(1)}" y="${gH - 7}" text-anchor="middle">${esc(barLabels[i])}</text>`).join("");
    const barModel = { kind: "panel", panel, series: visSeries, others, bars: true, geom: cfg };
    if (inModal) {
      if (S.zoom) S.zoom.model = barModel;
    } else {
      S.panels[String(panel.key)] = barModel;
    }
    const zoomAttr = !inModal ? ' data-zoomable="1"' : "";
    const modalAttr = inModal ? ' data-zoom="1"' : "";
    return `<svg viewBox="0 0 ${gW} ${gH}" data-panel="${esc(panel.key)}" data-step="${esc(step)}"${zoomAttr}${modalAttr} role="img" ` +
      `aria-label="${esc(panel.title)} at step ${esc(step)}">${scale}${bars}</svg>`;
  }

  function stepUnder(svg, event) {
    if (svg.dataset.step != null && svg.dataset.step !== "") return Number(svg.dataset.step);
    const model = panelModelOf(svg);
    if (!model || !model.ctx || !model.ctx.steps.length) return null;
    const cfg = model.geom || PANEL_GEOM;
    const gW = Number(cfg.PW), gL = Number(cfg.PL), gR = Number(cfg.PR);
    const box = svg.getBoundingClientRect();
    const x = (event.clientX - box.left) / (box.width || 1) * gW;
    const value = model.ctx.x0 + (x - gL) / (gW - gL - gR) * (model.ctx.x1 - model.ctx.x0);
    return model.ctx.steps.reduce((best, step) => Math.abs(step - value) < Math.abs(best - value) ? step : best, model.ctx.steps[0]);
  }

  // The crosshair of one panel at `step`: every panel gets one while the pointer is over any of them.
  function crosshair(svg, step) {
    const model = panelModelOf(svg), hover = svg.querySelector(".hover");
    if (!hover) return;
    if (!model || model.bars || step == null || !model.ctx?.steps?.length) { hover.innerHTML = ""; return; }
    const cfg = model.geom || PANEL_GEOM;
    const gW = Number(cfg.PW), gH = Number(cfg.PH), gL = Number(cfg.PL), gR = Number(cfg.PR), gT = Number(cfg.PT), gB = Number(cfg.PB);
    const x = gL + (step - model.ctx.x0) / (model.ctx.x1 - model.ctx.x0) * (gW - gL - gR);
    const bandW = Math.max(8, Math.min(24, (gW - gL - gR) / Math.max(model.ctx.steps.length, 1)));
    const band = svg.dataset.drill === "audit"
      ? `<rect class="pband" x="${(x - bandW / 2).toFixed(1)}" y="${gT}" width="${bandW.toFixed(1)}" height="${gH - gT - gB}"/>` : "";
    const dots = (model.panel.kind === "stack" ? arr(model.stackOverlays) : model.series).map((line) => {
      const point = pts(line.points).find((p) => p[0] === step);
      return point ? `<circle class="pdot c${tone(line.color)}" cx="${x.toFixed(1)}" cy="${model.scaleOf(line).Y(point[1]).toFixed(1)}" r="${cfg.inModal ? 5 : 4}"/>` : "";
    }).join("");
    hover.innerHTML = `${band}<line class="cross" x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${gT}" y2="${gH - gB}"/>${dots}`;
  }

  function panelTip(svg, step) {
    const model = panelModelOf(svg);
    if (!model || step == null) return null;
    if (isZoomSvg(svg) && S.zoom) S.zoom.hoverStep = step;
    const at = (points) => pts(points).find((p) => p[0] === step);
    const rowsOf = [...model.series, ...arr(model.stackOverlays)].map((line) => {
      const point = at(line.points), count = at(line.counts);
      const overlaid = model.others.map((other) => {
        const twin = arr(other.panel.series).find((candidate) => sameSeries(line, candidate));
        const found = twin ? at(twin.points) : null;
        return found ? `\n    <span class="k">${esc(other.id)}</span>  <b>${fmt(found[1], line.unit)}</b>` : "";
      }).join("");
      return point || overlaid ? `<i class="sw c${tone(line.color)}"></i> ${esc(line.label)}  <b>${point ? fmt(point[1], line.unit) : "\u2013"}</b>` +
        `${count ? ` <span class="k">(${num(count[1])})</span>` : ""}${overlaid}` : "";
    }).filter(Boolean);
    for (const extra of arr(model.extraLines)) {
      const overlaid = arr(extra.items).map(({ other, line }) => {
        const found = at(line.points);
        return found ? `\n    <span class="k">${esc(other.id)}</span>  <b>${fmt(found[1], extra.unit)}</b>` : "";
      }).filter(Boolean).join("");
      if (overlaid) rowsOf.push(`<i class="sw c${tone(extra.color)}"></i> ${esc(extra.label)}${overlaid}`);
    }
    const rowsText = rowsOf.join("\n");
    const asides = arr(model.panel.tips).filter(isObj).map((tip) => {
      const point = at(tip.points);
      return point ? `<span class="k">${esc(tip.label)}</span>  ${fmt(point[1], tip.unit)}` : "";
    }).filter(Boolean).join("\n");
    const drillNote = model.panel.key === "drift" && runHasAudit() ? `\n<span class="k">Click \u2192 Step ${esc(step)} Token Audit</span>` : "";
    return `<b>${esc(model.panel.title)}</b>  <span class="k">step</span> ${esc(step)}\n` +
      `${rowsText ? rowsText : `<span class="k">nothing logged at this step</span>`}${asides ? `\n${asides}` : ""}${drillNote}`;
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
      `<div data-part="ov-explorer">${S.explorer ? explorerBody(snap) : ""}</div></details>`;
  }

  // ----- timeline: steps by wall time, the candidates of one step, the spans of events.jsonl -----

  function timelineTab(snap) {
    const step = focusStep(snap);
    return timeline(snap, step) + matrix(snap, step) + gantt(snap, step);
  }

  const stepExtraLabel = (key, isAsync) => (isAsync && key === "timing_s/rollout_wall") ? "slot dispatch\u2192done (max)"
    : key === "timing_s/drift_probe" ? "drift probe"
    : key === "timing_s/mismatch_probe" ? "mismatch probe"
    : key.replace("timing_s/", "");

  function timeline(snap, step) {
    if (!snap.steps.length) {
      return `<div class="head"><h2>Steps</h2></div><div class="empty">No step has been logged yet.</div>`;
    }
    const isAsync = Boolean(snap?.overview?.is_async);
    const stepPhases = isAsync
      ? [["buffer_wait", "Buffer wait"], ["train", "Train"], ["publish", "Save / publish"]]
      : PHASES;
    const phaseTipName = (key) => key === "buffer_wait" ? "buffer wait" : key;
    const segments = snap.steps.map((s) => {
      const parts = stepPhases.map(([key]) => [key, s.phases[key] || 0]).concat([["other", s.other_s || 0]])
        .filter(([, value]) => isNum(value) && value > 0);
      const band = parts.length ? parts.map(([key, value]) => `<i class="ph-${esc(key)}" style="flex:${value.toFixed(3)}"></i>`).join("")
        : `<i class="ph-other" style="flex:1"></i>`;
      const tip = txt`Step ${s.step}${s.status === "running" ? " (in progress)" : ""}\n` +
        parts.map(([key, value]) => txt`${phaseTipName(key)}: ${secs(value)}`).join("\n");
      return `<button class="step-segment${s.status === "running" ? " running" : ""}" data-act="step" data-step="${esc(s.step)}" ` +
        `aria-current="${s.step === step}" style="flex-grow:${Math.max(s.total_s, 0.001).toFixed(3)}" data-tip="${esc(tip)}">` +
        `<span class="step-label">S${esc(s.step)}</span><span class="step-band">${band}</span>` +
        `<span class="step-len">${s.total_s ? secs(s.total_s) : "\u2013"}</span></button>`;
    }).join("");
    const s = snap.steps.find((entry) => entry.step === step);
    const extras = Object.entries(s.extra).map(([key, value]) => `<span>${esc(stepExtraLabel(key, isAsync))} ${secs(value)}</span>`);
    const detail = `<div class="step-detail"><b>Step ${esc(s.step)}${s.status === "running" ? " \u00b7 in progress" : ""}</b>` +
      stepPhases.filter(([key]) => s.phases[key] != null).map(([key, label]) =>
        `<span><i class="sw ph-${esc(key)}"></i>${esc(label)} ${secs(s.phases[key])}` +
        `${s.total_s ? ` <span class="muted">${pct(s.phases[key] / s.total_s)}</span>` : ""}</span>`).join("") +
      (s.other_s > 0.05 ? `<span><i class="sw ph-other"></i>Other ${secs(s.other_s)}</span>` : "") +
      `<span><b>total</b> ${secs(s.total_s)}</span>${extras.join("")}` +
      (s.reward_mean != null ? `<span><b>reward</b> ${num(s.reward_mean)}</span>` : "") +
      (s.groups ? `<span>${esc(s.zero_variance_groups)} of ${esc(s.groups)} groups zero-variance</span>` : "") + `</div>`;
    return `<div class="head"><h2>Steps</h2><span class="note">width follows wall time \u00b7 click a step to focus it</span>` +
      `<div class="grow"></div><div class="legend">${stepPhases.map(([key, label]) => `<span><i class="ph-${esc(key)}"></i>${esc(label)}</span>`).join("")}` +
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

  function strideSample(srcItems, count) {
    if (srcItems.length <= count) return srcItems;
    if (count <= 0) return [];
    const out = [];
    const stride = srcItems.length / count;
    for (let i = 0; i < count; i += 1) out.push(srcItems[Math.floor(i * stride)]);
    return out;
  }

  function sampleWindowSpans(events, limit) {
    if (events.length <= limit) return { kept: events, dropped: 0 };
    const backbone = [], sampleable = [];
    for (const e of events) {
      if (e.cat === "rollout" || e.pid === 2 || e.cat === "eval" || e.pid === 5) sampleable.push(e);
      else backbone.push(e);
    }
    const budget = Math.max(limit - backbone.length, 0);
    if (budget <= 0) {
      const keptCore = strideSample(backbone, limit);
      return { kept: keptCore, dropped: events.length - keptCore.length };
    }
    const keptExtra = strideSample(sampleable, budget);
    return { kept: [...backbone, ...keptExtra], dropped: events.length - (backbone.length + keptExtra.length) };
  }

  function sampleAsyncRollouts(rolloutItems, limit, hlGroups, step) {
    if (rolloutItems.length <= limit) return { kept: rolloutItems, dropped: 0 };
    const priority = [], rest = [];
    for (const sp of rolloutItems) {
      if ((sp.gid != null && hlGroups.has(sp.gid)) || (step != null && sp.step === step)) priority.push(sp);
      else rest.push(sp);
    }
    const budget = Math.max(limit - priority.length, 0);
    if (budget <= 0) {
      const sampledP = [];
      const strideP = priority.length / limit;
      for (let i = 0; i < limit; i += 1) sampledP.push(priority[Math.floor(i * strideP)]);
      return { kept: sampledP, dropped: rolloutItems.length - sampledP.length };
    }
    const sampledR = [];
    const strideR = rest.length / budget;
    for (let i = 0; i < budget; i += 1) sampledR.push(rest[Math.floor(i * strideR)]);
    return { kept: [...priority, ...sampledR], dropped: rolloutItems.length - (priority.length + sampledR.length) };
  }

  const hasAsyncTimeline = (snap) => Boolean(snap?.overview?.is_async && isObj(snap?.async_timeline));

  const stalenessClass = (g) => {
    if (g.open || !isNum(g.staleness)) return "stale-open";
    if (g.staleness <= 2) return "stale-low";
    if (g.staleness <= 6) return "stale-mid";
    return "stale-high";
  };

  function versionColorIdx(versions, ver) {
    if (!isNum(ver)) return 0;
    const at = versions.indexOf(ver);
    return ((at >= 0 ? at : Math.abs(Math.round(ver))) % SLOTS) + 1;
  }

  function asyncGanttModel(snap, step) {
    if (!hasAsyncTimeline(snap)) return null;
    const tl = snap.async_timeline;
    const allStepWins = isObj(tl.step_windows) ? tl.step_windows : {};
    const win = step != null ? own(allStepWins, String(step)) : null;
    const reqScope = S.asyncGantt === "step" || S.asyncGantt === "run" ? S.asyncGantt : "lifecycle";
    let scope = reqScope;
    let t0 = Number(tl.t0 || 0), t1 = Number(tl.t1 || 1);
    const hlGroups = new Set();
    let matchedRollouts = 0;
    if (win && isObj(win)) {
      for (const gid of arr(win.group_ids)) hlGroups.add(gid);
      matchedRollouts = isNum(win.rollout_count) ? win.rollout_count : 0;
      if (scope === "lifecycle" && Array.isArray(win.lifecycle) && win.lifecycle.length === 2) {
        [t0, t1] = [Number(win.lifecycle[0]), Number(win.lifecycle[1])];
      } else if (scope === "step" && Array.isArray(win.wall) && win.wall.length === 2) {
        [t0, t1] = [Number(win.wall[0]), Number(win.wall[1])];
      }
    } else if (scope !== "run") {
      scope = "run";
    }
    const span = Math.max(t1 - t0, 1);
    const trainerSteps = arr(tl.trainer_steps).filter((s) => isObj(s) && s.t0 < t1 && s.t1 > t0);
    const trainerPhases = arr(tl.trainer_phases).filter((p) => isObj(p) && p.t0 < t1 && p.t1 > t0);
    const publishes = arr(tl.publishes).filter((m) => isObj(m) && m.ts >= t0 && m.ts <= t1);
    const winRollouts = arr(tl.rollout_spans).filter((r) => isObj(r) && r.t0 < t1 && r.t1 > t0);
    const { kept: rolloutSpans, dropped } = sampleAsyncRollouts(winRollouts, GANTT_LIMIT, hlGroups, step);
    const groups = arr(tl.groups).filter((g) => isObj(g) && g.gen_t0 < t1 && g.wait_t1 > t0);
    const blObj = isObj(tl.backlog) ? tl.backlog : {};
    const allBl = arr(blObj.points).filter((p) => Array.isArray(p) && p.length >= 3);
    const backlogPoints = [];
    let prevPt = null;
    for (const pt of allBl) {
      if (pt[0] < t0) prevPt = pt;
      else if (pt[0] <= t1) {
        if (!backlogPoints.length && prevPt) backlogPoints.push([t0, prevPt[1], prevPt[2]]);
        backlogPoints.push(pt);
      } else break;
    }
    if (!backlogPoints.length && prevPt) backlogPoints.push([t0, prevPt[1], prevPt[2]]);
    const workerCount = isNum(tl.worker_count) ? tl.worker_count : 0;
    const compactThreshold = isNum(tl.compact_threshold) ? tl.compact_threshold : 24;
    const isCompactPool = workerCount > compactThreshold && !S.asyncWorkersExpanded;
    return {
      empty: false, async: true, tl, scope, step, t0, t1, span, hlGroups, matchedRollouts,
      trainerSteps, trainerPhases, publishes, rolloutSpans, allWinRollouts: winRollouts,
      totalRollouts: winRollouts.length, dropped,
      groups, backlogPoints, backlogCap: isNum(blObj.cap) ? blObj.cap : null,
      backlogCapLabel: blObj.cap_label ? String(blObj.cap_label) : "",
      backlogMaxY: isNum(blObj.max_y) ? blObj.max_y : 0,
      versions: arr(tl.versions).filter(isNum), workerCount, compactThreshold, isCompact: isCompactPool,
      count: trainerPhases.length + winRollouts.length,
    };
  }

  function sweepPeakConcurrency(spanList, t0, t1) {
    const edges = [];
    for (const sp of spanList) {
      const s = Math.max(sp.t0, t0), e = Math.min(sp.t1, t1);
      if (e > s) {
        edges.push([s, 1]);
        edges.push([e, -1]);
      }
    }
    edges.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let cur = 0, peak = 0;
    for (const [, d] of edges) {
      cur += d;
      if (cur > peak) peak = cur;
    }
    return peak;
  }

  function asyncCompactPoolHtml(gm, inModal) {
    const B = inModal ? 160 : 96;
    const weighted = new Array(B).fill(0);
    const badWeighted = new Array(B).fill(0);
    const verWeighted = Array.from({ length: B }, () => new Map());
    const stepUs = gm.span / B;
    const allSpans = arr(gm.allWinRollouts);
    for (const sp of allSpans) {
      const cl0 = Math.max(sp.t0, gm.t0);
      const cl1 = Math.min(sp.t1, gm.t1);
      if (cl1 <= cl0) continue;
      const b0 = Math.max(0, Math.min(B - 1, Math.floor((cl0 - gm.t0) / stepUs)));
      const b1 = Math.max(0, Math.min(B - 1, Math.floor((Math.max(cl1 - 1, cl0) - gm.t0) / stepUs)));
      for (let b = b0; b <= b1; b += 1) {
        const bt0 = gm.t0 + b * stepUs;
        const bt1 = bt0 + stepUs;
        const ov = Math.min(cl1, bt1) - Math.max(cl0, bt0);
        if (ov <= 0) continue;
        const frac = ov / stepUs;
        weighted[b] += frac;
        if (sp.bad) badWeighted[b] += frac;
        if (isNum(sp.v)) verWeighted[b].set(sp.v, (verWeighted[b].get(sp.v) || 0) + frac);
      }
    }
    const truePeak = Math.min(sweepPeakConcurrency(allSpans, gm.t0, gm.t1), Math.max(gm.workerCount, 0));
    const maxC = Math.max(gm.workerCount, truePeak, 1);
    const W = 1000, H = 52;
    const ptsCurve = weighted.map((c, i) => txt`${((i + 0.5) / B * W).toFixed(1)},${(H - 4 - (Math.min(c, maxC) / maxC) * (H - 8)).toFixed(1)}`);
    const compactLinePath = ptsCurve.length ? txt`M${ptsCurve.join(" L")}` : "";
    const compactAreaPath = ptsCurve.length ? txt`M0,${H - 4} L${ptsCurve.join(" L")} L${W},${H - 4} Z` : "";
    const densityCells = weighted.map((c, i) => {
      if (c <= 0) return "";
      const leftPct = (i / B) * 100;
      const widthPct = (1 / B) * 100;
      let domVer = null, domW = -1;
      for (const [v, wt] of verWeighted[i].entries()) {
        if (wt > domW) { domW = wt; domVer = v; }
      }
      const cls = badWeighted[i] > c / 2 ? "bad" : txt`vcol-${versionColorIdx(gm.versions, domVer)}`;
      const alpha = (0.18 + 0.82 * Math.min(c / maxC, 1)).toFixed(2);
      const bt0 = gm.t0 + i * stepUs, bt1 = bt0 + stepUs;
      const verSummary = [...verWeighted[i].entries()].sort((a, b) => b[1] - a[1]).slice(0, 3)
        .map(([v, wt]) => txt`v${v}: ${wt.toFixed(1)}`).join(", ");
      const bTip = txt`${secs(bt0 / 1e6)} \u2013 ${secs(bt1 / 1e6)}\nactive rollouts: ${c.toFixed(1)} / ${gm.workerCount}` +
        (verSummary ? txt`\nversions: ${verSummary}` : "") +
        (badWeighted[i] > 0.05 ? txt`\ninfra_failure: ${badWeighted[i].toFixed(1)}` : "");
      return `<i class="at-dcell ${esc(cls)}" style="left:${leftPct.toFixed(3)}%;width:${(widthPct + 0.08).toFixed(3)}%;opacity:${alpha}" data-tip="${esc(bTip)}"></i>`;
    }).join("");
    return `<div class="g-row at-compact-row"><div class="label">concurrency<div class="small">peak ${num(truePeak)} / ${num(gm.workerCount)}</div></div>` +
      `<div class="track at-curve-track"><svg class="at-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-label="Rollout concurrency curve">` +
      `<path class="at-area" d="${esc(compactAreaPath)}"/><path class="at-line" d="${esc(compactLinePath)}"/></svg></div></div>` +
      `<div class="g-row"><div class="label">version density</div><div class="track at-density-track">${densityCells}</div></div>`;
  }

  function backlogStepPath(ptsBl, idx, t0, span, svgW, svgH, maxY) {
    if (!ptsBl.length) return "";
    const xOf = (ts) => Math.max(0, Math.min(svgW, (ts - t0) / span * svgW));
    const yOf = (val) => svgH - 5 - (val / maxY) * (svgH - 10);
    const blSegs = [];
    let prevX = xOf(ptsBl[0][0]), prevY = yOf(ptsBl[0][idx]);
    blSegs.push(txt`M${prevX.toFixed(1)},${prevY.toFixed(1)}`);
    for (let i = 1; i < ptsBl.length; i += 1) {
      const nx = xOf(ptsBl[i][0]), ny = yOf(ptsBl[i][idx]);
      blSegs.push(txt`H${nx.toFixed(1)} V${ny.toFixed(1)}`);
      prevX = nx; prevY = ny;
    }
    if (prevX < svgW) blSegs.push(txt`H${svgW.toFixed(1)}`);
    return blSegs.join(" ");
  }

  function asyncBacklogSvgHtml(gm) {
    const W = 1000, H = 64;
    const ptsBl = gm.backlogPoints;
    const maxY = Math.max(gm.backlogMaxY, gm.backlogCap || 0, ...ptsBl.map((p) => Math.max(p[1], p[2])), 1);
    const yOf = (val) => H - 5 - (val / maxY) * (H - 10);
    const readyPath = backlogStepPath(ptsBl, 1, gm.t0, gm.span, W, H, maxY);
    const runPath = backlogStepPath(ptsBl, 2, gm.t0, gm.span, W, H, maxY);
    const capLine = gm.backlogCap != null
      ? `<line class="at-cap" x1="0" x2="${W}" y1="${yOf(gm.backlogCap).toFixed(1)}" y2="${yOf(gm.backlogCap).toFixed(1)}"/>`
      : "";
    const lastReady = ptsBl.length ? ptsBl[ptsBl.length - 1][1] : 0;
    const lastRun = ptsBl.length ? ptsBl[ptsBl.length - 1][2] : 0;
    const maxReady = Math.max(...ptsBl.map((p) => p[1]), 0);
    const blTip = txt`Buffer Backlog (max y=${maxY})\nready: peak ${maxReady}, end ${lastReady}\nrunning: end ${lastRun}` +
      (gm.backlogCapLabel ? txt`\n${gm.backlogCapLabel}` : "");
    return `<div class="g-row at-backlog-row"><div class="label">ready / running<div class="small">max ${num(maxY)}${gm.backlogCapLabel ? ` \u00b7 ${esc(gm.backlogCapLabel)}` : ""}</div></div>` +
      `<div class="track at-backlog-track" data-tip="${esc(blTip)}"><svg class="at-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-label="Buffer backlog step curve">` +
      `${capLine}<path class="at-bl-run" d="${esc(runPath)}"/><path class="at-bl-ready" d="${esc(readyPath)}"/></svg></div></div>`;
  }

  function asyncGanttChartHtml(snap, step, inModal = false) {
    const gm = asyncGanttModel(snap, step);
    if (!gm || gm.empty) return "";
    const frac = inModal ? [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1] : [0, 0.25, 0.5, 0.75, 1];
    const zTicks = frac.map((f) => `<span style="left:${f * 100}%">${secs((gm.t0 + f * gm.span) / 1e6)}</span>`).join("");

    // Full-height publish vertical lines spanning all 5 swimlanes.
    const pubVLines = gm.publishes.map((m) => {
      const lp = Math.max(0, Math.min(100, (m.ts - gm.t0) / gm.span * 100));
      return `<i class="at-pub-vline" style="left:${lp.toFixed(3)}%"></i>`;
    }).join("");

    // 1. Trainer Steps swimlane
    const stepFrames = gm.trainerSteps.map((s) => {
      const left = Math.max((s.t0 - gm.t0) / gm.span, 0) * 100;
      const right = Math.min((s.t1 - gm.t0) / gm.span, 1) * 100;
      const width = Math.max(right - left, 0);
      const isSel = s.step === step;
      const tip = txt`Step ${s.step}\n${secs((s.t1 - s.t0) / 1e6)} \u00b7 ${secs(s.t0 / 1e6)} \u2013 ${secs(s.t1 / 1e6)}`;
      return `<button class="at-step-frame${isSel ? " hl" : ""}" data-act="step" data-step="${esc(s.step)}" ` +
        `style="left:${left.toFixed(3)}%;width:${width.toFixed(3)}%" data-tip="${esc(tip)}"><span>S${esc(s.step)}</span></button>`;
    }).join("");
    const phaseBars = gm.trainerPhases.map((p) => {
      const left = Math.max((p.t0 - gm.t0) / gm.span, 0) * 100;
      const right = Math.min((p.t1 - gm.t0) / gm.span, 1) * 100;
      const width = Math.max(right - left, 0);
      const tip = txt`${p.name}${p.step != null ? txt` (step ${p.step})` : ""}\n${secs(p.dur / 1e6)} \u00b7 starts at ${secs(p.t0 / 1e6)}`;
      return `<i class="g-bar at-ph-${esc(p.kind)}" style="left:${left.toFixed(3)}%;width:${width.toFixed(3)}%" data-tip="${esc(tip)}"></i>`;
    }).join("");
    const laneTrainer = `<div class="at-lane" data-swimlane="trainer">` +
      `<div class="at-lane-head"><span>1. Trainer Steps</span><div class="legend">` +
      `<span><i class="at-ph-buffer_wait"></i>buffer wait</span><span><i class="at-ph-train"></i>train</span>` +
      `<span><i class="at-ph-save"></i>save</span><span><i class="at-ph-publish"></i>publish</span>` +
      `<span><i class="at-ph-probe"></i>probe</span><span><i class="at-ph-eval"></i>eval</span></div></div>` +
      `<div class="g-row"><div class="label">step frame</div><div class="track at-step-track">${stepFrames}</div></div>` +
      `<div class="g-row"><div class="label">phases</div><div class="track">${phaseBars}</div></div></div>`;

    // 2. Weight Publish swimlane
    const pubMarkers = gm.publishes.map((m) => {
      const lp = Math.max(0, Math.min(100, (m.ts - gm.t0) / gm.span * 100));
      const tip = txt`${m.label}\nat ${secs(m.ts / 1e6)}${m.step != null ? txt` \u00b7 step ${m.step}` : ""}`;
      return `<span class="at-pub-chip" style="left:${lp.toFixed(3)}%" data-tip="${esc(tip)}">${esc(m.label)}</span>`;
    }).join("");
    const lanePublish = `<div class="at-lane" data-swimlane="publish">` +
      `<div class="g-row at-pub-row"><div class="label">2. Weight Publish</div>` +
      `<div class="track at-pub-track">${pubMarkers || `<span class="small muted">no publish in window</span>`}</div></div></div>`;

    // 3. Rollout Producer Pool swimlane
    const winVersions = [...new Set(arr(gm.allWinRollouts).map((sp) => sp.v).filter(isNum))].sort((a, b) => a - b);
    const verLegend = winVersions.slice(0, 12).map((v) =>
      `<span><i class="vcol-${versionColorIdx(gm.versions, v)}"></i>v${esc(v)}</span>`).join("") +
      (winVersions.length > 12 ? `<span class="muted">+${winVersions.length - 12}</span>` : "");
    const expandBtn = gm.workerCount > gm.compactThreshold
      ? `<button class="btn mini" data-act="toggle-workers" aria-pressed="${S.asyncWorkersExpanded ? "true" : "false"}">` +
        `${S.asyncWorkersExpanded ? "Collapse workers" : `Expand all ${num(gm.workerCount)} workers`}</button>`
      : "";
    let poolRows = "";
    if (gm.isCompact) {
      poolRows = asyncCompactPoolHtml(gm, inModal);
    } else {
      const byWorker = new Map();
      for (const sp of gm.rolloutSpans) {
        if (!byWorker.has(sp.w)) byWorker.set(sp.w, []);
        byWorker.get(sp.w).push(sp);
      }
      const workers = [...byWorker.keys()].sort((a, b) => a - b);
      poolRows = workers.map((w) => {
        const bars = byWorker.get(w).map((sp) => {
          const left = Math.max((sp.t0 - gm.t0) / gm.span, 0) * 100;
          const right = Math.min((sp.t1 - gm.t0) / gm.span, 1) * 100;
          const width = Math.max(right - left, 0);
          const isHl = (sp.gid != null && gm.hlGroups.has(sp.gid)) || (step != null && sp.step === step);
          const cls = sp.bad ? "bad" : txt`vcol-${versionColorIdx(gm.versions, sp.v)}`;
          const verStr = isNum(sp.v) ? txt`v${sp.v}${sp.vd ? " (dispatch)" : ""}` : "unknown";
          const spTip = txt`${sp.rid}\n${secs(sp.dur / 1e6)} \u00b7 starts at ${secs(sp.t0 / 1e6)}\npolicy: ${verStr}` +
            (sp.gid ? txt`\ngroup: ${sp.gid}` : "") +
            (sp.step != null ? txt`\nconsumed: step ${sp.step}` : "\nconsumed: pending") +
            (sp.task ? txt`\ntask: ${sp.task}` : "") +
            (sp.bad ? "\noutcome: infra_failure" : "");
          return `<i class="g-bar ${esc(cls)}${isHl ? " hl" : ""}" style="left:${left.toFixed(3)}%;width:${width.toFixed(3)}%" data-tip="${esc(spTip)}"></i>`;
        }).join("");
        return `<div class="g-row"><div class="label"><span class="muted">worker ${esc(w)}</span></div><div class="track">${bars}</div></div>`;
      }).join("");
    }
    const laneRollout = `<div class="at-lane" data-swimlane="rollout">` +
      `<div class="at-lane-head"><span>3. Rollout Producer Pool <span class="muted">(${num(gm.workerCount)} workers \u00b7 ${num(gm.totalRollouts)} spans)</span></span>` +
      `<div class="legend">${verLegend}<span><i class="sw-bad"></i>failed</span></div>${expandBtn}</div>` +
      `${poolRows || `<div class="g-row"><div class="label"></div><div class="track"><span class="small muted">no rollout spans in window</span></div></div>`}</div>`;

    // 4. Group Lifecycle swimlane
    const byGroupRow = new Map();
    for (const g of gm.groups) {
      if (!byGroupRow.has(g.row)) byGroupRow.set(g.row, []);
      byGroupRow.get(g.row).push(g);
    }
    const gRowIds = [...byGroupRow.keys()].sort((a, b) => a - b);
    const groupRows = gRowIds.map((rIdx) => {
      const glRowItems = byGroupRow.get(rIdx).map((g) => {
        const genL = Math.max((g.gen_t0 - gm.t0) / gm.span, 0) * 100;
        const genR = Math.min((g.gen_t1 - gm.t0) / gm.span, 1) * 100;
        const genW = Math.max(genR - genL, 0);
        const waitL = Math.max((g.gen_t1 - gm.t0) / gm.span, 0) * 100;
        const waitR = Math.min((g.wait_t1 - gm.t0) / gm.span, 1) * 100;
        const waitW = g.generating ? 0 : Math.max(waitR - waitL, 0);
        const isHl = gm.hlGroups.has(g.gid) || (step != null && g.step === step);
        const sCls = stalenessClass(g);
        const genDur = (g.gen_t1 - g.gen_t0) / 1e6;
        const waitDur = g.generating ? 0 : Math.max(g.wait_t1 - g.gen_t1, 0) / 1e6;
        const gTip = txt`Group ${g.gid}${g.task ? txt` (${g.task})` : ""}\n` +
          txt`generation: ${secs(genDur)} (${g.count} rollouts${g.bad_count ? txt`, ${g.bad_count} failed` : ""})${g.generating ? " (in progress)" : ""}\n` +
          (g.generating ? "status: generating" : txt`buffer wait: ${secs(waitDur)}${g.open ? " (waiting)" : ""}\nconsumed: ${g.step != null ? txt`Step ${g.step}` : "unconsumed"}`) +
          (isNum(g.staleness) ? txt` \u00b7 staleness ${num(g.staleness, 2)}` : "");
        const glTagText = g.generating ? "generating" : g.step != null ? `\u2192 S${esc(g.step)}` : "waiting";
        const tagLeft = Math.min(Math.max(waitR, genR), 96);
        const genBar = genW > 0
          ? `<i class="gl-gen ${esc(sCls)}${g.generating ? " open" : ""}${isHl ? " hl" : ""}" style="left:${genL.toFixed(3)}%;width:${genW.toFixed(3)}%" data-tip="${esc(gTip)}"></i>`
          : "";
        const waitBar = waitW > 0
          ? `<i class="gl-wait ${esc(sCls)}${g.open ? " open" : ""}${isHl ? " hl" : ""}" style="left:${waitL.toFixed(3)}%;width:${waitW.toFixed(3)}%" data-tip="${esc(gTip)}"></i>`
          : "";
        const tagHtml = Math.max(waitR, genR) > 0 && genL < 100
          ? `<span class="gl-tag${isHl ? " hl" : ""}" style="left:${tagLeft.toFixed(3)}%">${glTagText}</span>`
          : "";
        return `${genBar}${waitBar}${tagHtml}`;
      }).join("");
      return `<div class="g-row"><div class="label"><span class="muted">g-row ${esc(rIdx)}</span></div><div class="track at-gl-track">${glRowItems}</div></div>`;
    }).join("");
    const laneGroups = `<div class="at-lane" data-swimlane="groups">` +
      `<div class="at-lane-head"><span>4. Group Lifecycle <span class="muted">(${num(gm.groups.length)} groups in window)</span></span>` +
      `<div class="legend"><span><i class="gl-sw stale-low"></i>staleness \u2264 2</span><span><i class="gl-sw stale-mid"></i>3\u20136</span>` +
      `<span><i class="gl-sw stale-high"></i>&gt; 6</span><span><i class="gl-sw gl-hatched"></i>buffer wait</span></div></div>` +
      `${groupRows || `<div class="g-row"><div class="label"></div><div class="track"><span class="small muted">no groups in window</span></div></div>`}</div>`;

    // 5. Buffer Backlog swimlane
    const laneBacklog = `<div class="at-lane" data-swimlane="backlog">` +
      `<div class="at-lane-head"><span>5. Buffer Backlog</span>` +
      `<div class="legend"><span><i class="c1"></i>ready backlog</span><span><i class="c3"></i>running groups</span>` +
      `${gm.backlogCapLabel ? `<span><i class="c4"></i>${esc(gm.backlogCapLabel)}</span>` : ""}</div></div>` +
      `${asyncBacklogSvgHtml(gm)}</div>`;

    return `<div class="gantt async-gantt"><div class="g-axis"><div></div><div class="ticks">${zTicks}</div></div>` +
      `<div class="at-body"><div class="at-pub-overlay" aria-hidden="true">${pubVLines}</div>` +
      `${laneTrainer}${lanePublish}${laneRollout}${laneGroups}${laneBacklog}</div></div>` +
      (gm.dropped ? `<p class="small">${num(gm.dropped)} additional rollout spans in this window were sampled out; narrow the window or download the Perfetto trace to see them all.</p>` : "");
  }

  function ganttModel(snap, step) {
    if (hasAsyncTimeline(snap)) return asyncGanttModel(snap, step);
    const loaded = S.trace[S.run];
    if (!snap || !snap.num_events || !loaded) return null;
    const all = arr(loaded.trace.traceEvents).filter(isObj);
    const lanes = new Map();
    const threads = new Map();
    for (const e of all) {
      if (e.ph === "M" && e.name === "process_name" && isObj(e.args)) lanes.set(e.pid, e.args.name);
      else if (e.ph === "M" && e.name === "thread_name" && isObj(e.args)) threads.set(txt`${e.pid}:${e.tid}`, e.args.name);
    }
    let events = all.filter((e) => e.ph === "X");
    if (!events.length) return { empty: true, whole: true, count: 0, dropped: 0, t0: 0, span: 1, ordered: [], lanes, threads };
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
    const total = events.length;
    const { kept, dropped } = sampleWindowSpans(events, GANTT_LIMIT);
    events = kept;
    const rows = new Map();
    for (const e of events) {
      const key = txt`${e.pid}:${e.tid}`;
      if (!rows.has(key)) rows.set(key, { pid: e.pid, tid: e.tid, bars: [] });
      rows.get(key).bars.push(e);
    }
    const ordered = [...rows.values()].sort((a, b) => a.pid - b.pid || a.tid - b.tid);
    return { empty: false, async: false, whole, count: total, dropped, t0, span, ordered, lanes, threads };
  }

  function ganttChartHtml(snap, step, inModal = false) {
    if (hasAsyncTimeline(snap)) return asyncGanttChartHtml(snap, step, inModal);
    const gm = ganttModel(snap, step);
    if (!gm || gm.empty) return "";
    const zRows = gm.ordered.map((row, at) => {
      const lane = gm.lanes.get(row.pid) || "other";
      const bars = row.bars.map((e) => {
        const left = Math.max((e.ts - gm.t0) / gm.span, 0) * 100;
        const width = Math.min((e.ts + e.dur - gm.t0) / gm.span, 1) * 100 - left;
        const args = Object.entries(isObj(e.args) ? e.args : {}).map(([key, value]) => txt`${key}: ${value}`).join("\n");
        const bad = e.args && (e.args.outcome === "infra_failure" || e.args.error);
        return `<i class="g-bar ${esc(lane)}${bad ? " bad" : ""}" style="left:${left.toFixed(3)}%;width:${Math.max(width, 0).toFixed(3)}%" ` +
          `data-tip="${esc(txt`${e.name}\n${secs(e.dur / 1e6)} \u00b7 starts at ${secs(e.ts / 1e6)}${args ? txt`\n${args}` : ""}`)}"></i>`;
      }).join("");
      const first = at === 0 || gm.ordered[at - 1].pid !== row.pid;
      const tName = gm.threads?.get(txt`${row.pid}:${row.tid}`);
      const subLbl = tName && tName !== lane ? tName
        : ["rollout", "eval"].includes(lane) ? txt`slot ${row.tid}` : "";
      return `<div class="g-row${first ? " g-lane" : ""}"><div class="label">${first ? esc(lane) : ""}` +
        `${subLbl ? ` <span class="muted">${esc(subLbl)}</span>` : ""}</div>` +
        `<div class="track">${bars}</div></div>`;
    }).join("");
    const frac = inModal ? [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1] : [0, 0.25, 0.5, 0.75, 1];
    const zTicks = frac.map((f) => `<span style="left:${f * 100}%">${secs((gm.t0 + f * gm.span) / 1e6)}</span>`).join("");
    return `<div class="gantt"><div class="g-axis"><div></div><div class="ticks">${zTicks}</div></div>${zRows}</div>` +
      (gm.dropped ? `<p class="small">${num(gm.dropped)} more spans in this window are not drawn; download the trace to see them all.</p>` : "");
  }

  function gantt(snap, step) {
    if (hasAsyncTimeline(snap)) {
      const gm = asyncGanttModel(snap, step);
      const asyncTitle = `<h2>Spans</h2><span class="note">5-swimlane async timeline` +
        `${gm && gm.scope === "lifecycle" && step != null ? ` \u00b7 Step ${esc(step)} consumed ${num(gm.matchedRollouts)} rollout(s)` : ""}</span><div class="grow"></div>`;
      const zoomBtn = gm && !gm.empty ? zoomButton("gantt", "gantt", "Spans") : "";
      const scopeSwitch = `<div class="switch" role="group" aria-label="Async timeline window">` +
        `<button data-act="agantt" data-agantt="lifecycle" aria-pressed="${gm && gm.scope === "lifecycle" ? "true" : "false"}">Consumed lifecycle</button>` +
        `<button data-act="agantt" data-agantt="step" aria-pressed="${gm && gm.scope === "step" ? "true" : "false"}">Step wall-clock</button>` +
        `<button data-act="agantt" data-agantt="run" aria-pressed="${gm && gm.scope === "run" ? "true" : "false"}">Whole run</button></div>`;
      const controls = `${scopeSwitch}<button class="btn" data-act="perfetto" title="Chrome Trace JSON: open it at ui.perfetto.dev">Download Perfetto .trace.json</button>${zoomBtn}`;
      return `<div class="head">${asyncTitle}${controls}</div>${asyncGanttChartHtml(snap, step, false)}`;
    }
    const ganttTitle = `<h2>Spans</h2><span class="note">events.jsonl spans by lane</span><div class="grow"></div>`;
    const loaded = S.trace[S.run];
    if (!snap.num_events) {
      return `<div class="head">${ganttTitle}</div><div class="empty">This run has no events.jsonl (no TraceRecorder was attached).</div>`;
    }
    if (!loaded) return `<div class="head">${ganttTitle}</div><div class="empty">Reading the timeline\u2026</div>`;
    const gm = ganttModel(snap, step);
    const whole = !gm || gm.whole;
    const zoomBtn = gm && !gm.empty ? zoomButton("gantt", "gantt", "Spans") : "";
    const controls = `<div class="switch"><button data-act="gantt" data-gantt="step" aria-pressed="${!whole}">Step ${esc(step ?? "")}</button>` +
      `<button data-act="gantt" data-gantt="run" aria-pressed="${whole ? "true" : "false"}">Whole run</button></div>` +
      `<button class="btn" data-act="perfetto" title="Chrome Trace JSON: open it at ui.perfetto.dev">Download Perfetto .trace.json</button>${zoomBtn}`;
    if (!gm || gm.empty) {
      return `<div class="head">${ganttTitle}${controls}</div><div class="empty">No span events were logged in events.jsonl.</div>`;
    }
    return `<div class="head">${ganttTitle}${controls}</div>${ganttChartHtml(snap, step, false)}`;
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
    const evalKeys = ["policy_version", "num_total", "num_graded", "num_no_verdict", "num_infra_failures",
      "math/exact_match_rate", "pass_at_1", "mean_reward", "avg_output_tokens", "length_hit_rate",
      "thinking_closed_rate"];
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
    if (!(stepSize > 0) || !Number.isFinite(stepSize)) return [lo];
    const out = [];
    let v = Math.ceil(lo / stepSize - 1e-9) * stepSize;
    for (let guard = 0; guard < 64 && v <= hi + stepSize * 1e-9; guard += 1) {
      out.push(snapZero(v, stepSize));
      const next = v + stepSize;
      if (!(next > v)) break;
      v = next;
    }
    return out;
  }
  const axisLabel = (v, prec = 3) => Math.abs(v) >= 1e4 ? `${Number((v / 1e3).toPrecision(prec))}k`
    : Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(prec - 3) : String(Number(v.toPrecision(prec)));

  const isMismatchChart = (name) => String(name).startsWith("train_infer_mismatch/") || String(name).startsWith("rollout_corr/");

  function chart(name, lines, geom = CHART_GEOM, hidden = null) {
    const cfg = geom || CHART_GEOM;
    const gW = Number(cfg.W), gH = Number(cfg.H), gL = Number(cfg.L), gR = Number(cfg.R), gT = Number(cfg.T), gB = Number(cfg.B);
    const yTickCount = Number(cfg.yTicks || 3), xTickCount = Number(cfg.xTicks || 3), inModal = Boolean(cfg.inModal);
    const visLines = hidden && hidden.size ? lines.filter((line) => !hidden.has(line.id)) : lines;
    if (hidden && hidden.size && !visLines.length) {
      if (inModal && S.zoom) S.zoom.model = null;
      return `<svg viewBox="0 0 ${gW} ${gH}" data-chart="${esc(name)}"${inModal ? ' data-zoom="1"' : ""} role="img" ` +
        `aria-label="${esc(name)} by step"><text class="zempty-msg" x="${(gW / 2).toFixed(1)}" y="${(gH / 2).toFixed(1)}" ` +
        `text-anchor="middle">All series hidden \u2014 click a legend item to show.</text></svg>`;
    }
    const points = visLines.flatMap((line) => line.points);
    const scalePts = visLines.flatMap((line) => S.ema && S.emaWeight > 0 && line.points.length > 2
      ? [...line.points, ...emaPoints(line.points, S.emaWeight)] : line.points);
    let x0 = Math.min(...points.map((p) => p[0])), x1 = Math.max(...points.map((p) => p[0]));
    let y0 = Math.min(...scalePts.map((p) => p[1])), y1 = Math.max(...scalePts.map((p) => p[1]));
    if (x0 === x1) [x0, x1] = [x0 - 0.5, x1 + 0.5];
    const yMag = Math.max(Math.abs(y0), Math.abs(y1));
    if (y1 <= y0 || (yMag > 0 && y1 - y0 <= 1e-9 * yMag)) {
      const spanPad = Math.abs(y0) * 0.1 || 0.5;
      [y0, y1] = [y0 - spanPad, y1 + spanPad];
    }
    const pad = (y1 - y0) * 0.06;
    [y0, y1] = [y0 - pad, y1 + pad];
    const X = (v) => gL + (v - x0) / (x1 - x0) * (gW - gL - gR), Y = (v) => gT + (1 - (v - y0) / (y1 - y0)) * (gH - gT - gB);
    const yTicks = ticksFor(y0, y1, yTickCount).map((v) => `<line class="grid" x1="${gL}" x2="${gW - gR}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}"/>` +
      `<text class="axis" x="${gL - 6}" y="${(Y(v) + 3.5).toFixed(1)}" text-anchor="end">${esc(axisLabel(v))}</text>`).join("");
    const steps = [...new Set(points.map((p) => p[0]))].sort((a, b) => a - b);
    const labelled = inModal
      ? (steps.length <= xTickCount + 1 ? steps
        : ticksFor(steps[0], steps.at(-1), xTickCount).filter((v) => Number.isInteger(v) && v >= steps[0] && v <= steps.at(-1)))
      : (steps.length <= 2 ? steps : [steps[0], steps[Math.floor((steps.length - 1) / 2)], steps.at(-1)]);
    const xTicks = labelled.map((v, i) => `<text class="axis" x="${X(v).toFixed(1)}" y="${gH - 6}" text-anchor="` +
      `${i === 0 ? "start" : i === labelled.length - 1 ? "end" : "middle"}">${esc(v)}</text>`).join("");
    const linePath = (ptsList) => ptsList.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
    const drawn = [...visLines].reverse().map((line) => {
      if (line.points.length === 1) {
        return `<circle class="dot" cx="${X(line.points[0][0]).toFixed(1)}" cy="${Y(line.points[0][1]).toFixed(1)}" r="${inModal ? 5 : 4}" fill="${esc(line.color)}"/>`;
      }
      const smoothed = S.ema && S.emaWeight > 0 && line.points.length > 2;
      if (!smoothed) return `<path class="line" stroke="${esc(line.color)}" d="${linePath(line.points)}"/>`;
      return `<path class="line faint" stroke="${esc(line.color)}" d="${linePath(line.points)}"/>` +
        `<path class="line" stroke="${esc(line.color)}" d="${linePath(emaPoints(line.points, S.emaWeight))}"/>`;
    }).join("");
    const chartModel = { kind: "chart", lines: visLines, steps, x0, x1, y0, y1, W: gW, H: gH, L: gL, R: gR, T: gT, B: gB, inModal };
    if (inModal) {
      if (S.zoom) S.zoom.model = chartModel;
    } else {
      S.charts[name] = chartModel;
    }
    const drillable = isMismatchChart(name) && runHasAudit();
    const drillAttr = drillable ? ' data-drill="audit"' : "";
    const zoomAttr = !inModal && !drillable ? ' data-zoomable="1"' : "";
    const modalAttr = inModal ? ' data-zoom="1"' : "";
    const svgHtml = `<svg viewBox="0 0 ${gW} ${gH}" data-chart="${esc(name)}"${drillAttr}${zoomAttr}${modalAttr} role="img" aria-label="${esc(name)} by step">${yTicks}${xTicks}` +
      `<line class="grid" x1="${gL}" x2="${gW - gR}" y1="${gH - gB}" y2="${gH - gB}"/>${drawn}<g class="hover"></g></svg>`;
    if (inModal) return svgHtml;
    const first = lines[0].points.at(-1);
    return `<div class="chart"><div class="name" title="${esc(name)}">${pinButton(name)}<span>${esc(name)}</span>${zoomButton("chart", name, name)}</div>` +
      `<div class="last">${num(first[1], 4)}<em>step ${esc(first[0])}${lines.length > 1 ? ` \u00b7 ${esc(lines[0].id)}` : ""}</em></div>${svgHtml}</div>`;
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

  function chartStepUnder(svg, event) {
    const model = chartModelOf(svg);
    if (!model || !model.steps.length) return null;
    const box = svg.getBoundingClientRect();
    const x = (event.clientX - box.left) / (box.width || 1) * model.W;
    const value = model.x0 + (x - model.L) / (model.W - model.L - model.R) * (model.x1 - model.x0);
    return model.steps.reduce((best, s) => Math.abs(s - value) < Math.abs(best - value) ? s : best, model.steps[0]);
  }

  function chartHover(svg, event, forcedStep = null) {
    const model = chartModelOf(svg);
    if (!model || !model.steps.length) return null;
    const step = forcedStep != null
      ? (model.steps.includes(forcedStep) ? forcedStep
        : model.steps.reduce((best, s) => Math.abs(s - forcedStep) < Math.abs(best - forcedStep) ? s : best, model.steps[0]))
      : chartStepUnder(svg, event);
    if (step == null) return null;
    if (isZoomSvg(svg) && S.zoom) S.zoom.hoverStep = step;
    const X = model.L + (step - model.x0) / (model.x1 - model.x0) * (model.W - model.L - model.R);
    const Y = (v) => model.T + (1 - (v - model.y0) / (model.y1 - model.y0)) * (model.H - model.T - model.B);
    const hits = model.lines.map((line) => ({ line, point: line.points.find((p) => p[0] === step) })).filter((h) => h.point);
    const hoverEl = svg.querySelector(".hover");
    if (hoverEl) {
      hoverEl.innerHTML = `<line class="cross" x1="${X.toFixed(1)}" x2="${X.toFixed(1)}" y1="${esc(model.T)}" y2="${model.H - model.B}"/>` +
        hits.map((h) => `<circle class="dot" cx="${X.toFixed(1)}" cy="${Y(h.point[1]).toFixed(1)}" r="${model.inModal ? 5 : 4}" fill="${esc(h.line.color)}"/>`).join("");
    }
    const drillLine = svg.dataset.drill === "audit" ? `\n<span class="k">Click \u2192 Step ${esc(step)} Token Audit</span>` : "";
    return `<b>${esc(svg.dataset.chart)}</b>\n<span class="k">step</span> ${esc(step)}\n` +
      hits.map((h) => `<i class="sw" style="background:${esc(h.line.color)}"></i> ${model.lines.length > 1 ? `${esc(h.line.id)}  ` : ""}` +
        `<b>${num(h.point[1], 5)}</b>`).join("\n") + drillLine;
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
    return JSON.stringify(shown.map((r) => [r.i, r.cell, r.reward, r.status, arr(r.audit).length]));
  }

  function trajSnapshot(index) {
    const rows = filtered(index.rollouts);
    const f = S.f;
    const steps = [...new Set(index.rollouts.map((r) => r.step))].sort((a, b) => a - b);
    if (f.step !== "" && !steps.some((s) => String(s) === f.step)) steps.push(f.step);  // a drill-down to a step with no rollout
    // Keep the currently viewed rollout whenever it still matches the active filters; pick the newest match otherwise.
    if (S.sel == null || !rows.some((r) => r.i === S.sel)) S.sel = rows.length ? rows[rows.length - 1].i : null;
    let shown = rows.slice(-LIST_LIMIT).reverse();
    if (S.sel != null && rows.some((r) => r.i === S.sel) && !shown.some((r) => r.i === S.sel)) {
      const selRow = index.rollouts[S.sel];
      if (selRow) shown = [...shown, selRow];
    }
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
      if (!fromAuto) keepInContainer(tlistEl, tlistEl.querySelector("[aria-current='true']"));
      prev.listSig = state.listSig;
      prev.firstShown = nextFirst;
    } else if (tlistEl && S.sel !== prevSel) {
      // Toggle aria-current in place without rebuilding .tlist so clicked rows keep focus and DOM identity.
      const oldRow = prevSel != null ? tlistEl.querySelector(txt`.trow[data-i="${prevSel}"]`) : null;
      if (oldRow) oldRow.setAttribute("aria-current", "false");
      const newRow = S.sel != null ? tlistEl.querySelector(txt`.trow[data-i="${S.sel}"]`) : null;
      if (newRow) {
        newRow.setAttribute("aria-current", "true");
        if (!fromAuto) keepInContainer(tlistEl, newRow);
      }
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
      else if (S.sel !== prevSel) scrollWindowToTwoTop(root);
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
      `<div class="grow"></div><span class="kbd-hint"><kbd>\u2191</kbd><kbd>\u2193</kbd> rollout \u00b7 <kbd>\u2190</kbd><kbd>\u2192</kbd> step \u00b7 <kbd>a</kbd> audit \u00b7 <button class="kbd-help" data-act="help" title="Keyboard shortcuts"><kbd>?</kbd> help</button></span>` +
      `<span class="small" data-part="t-count">${esc(state.countText)}</span>` +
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
        const audited = arr(light.audit).includes(seg.index) || (!BUNDLE && runHasAudit());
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

  const visibleToken = (raw) => {
    const s = String(raw ?? "");
    if (s === "") return "\u2205";
    return s.replace(/ /g, "\u2423").replace(/\n/g, "\u21b5").replace(/\r/g, "\u240d").replace(/\t/g, "\u21e5")
      .replace(/[\u0000-\u0008\u000b-\u001f\u007f]/g, (c) => txt`\\x${c.charCodeAt(0).toString(16).padStart(2, "0")}`);
  };
  const isWhitespaceOrEmpty = (raw) => {
    const s = String(raw ?? "");
    return s === "" || /^\s+$/.test(s);
  };
  const auditSegCount = (r) => Math.max(Number(r?.num_segments) || 0, ...arr(r?.audit).filter(isNum).map((s) => s + 1), 1);
  function spikeTargetOf(light, sortBy = S.auditSort) {
    const sm = isObj(light?.audit_summary) ? light.audit_summary : null;
    if (!sm) return null;
    const useK3 = sortBy === "k3_kl" && isNum(sm.k3_spike_pos);
    const spSeg = useK3 ? sm.k3_spike_seg : sm.spike_seg;
    const spPos = useK3 ? sm.k3_spike_pos : sm.spike_pos;
    if (!isNum(spPos)) return null;
    return {
      seg: isNum(spSeg) && arr(light.audit).includes(spSeg) ? spSeg : (arr(light.audit)[0] ?? 0),
      pos: spPos,
    };
  }
  function applySpikeTarget(light, shouldScroll = false) {
    const target = spikeTargetOf(light, S.auditSort);
    if (target) {
      S.seg = target.seg;
      S.focusedToken = target.pos;
      S.scrollToToken = Boolean(shouldScroll);
    } else {
      S.seg = arr(light?.audit)[0] ?? 0;
      S.focusedToken = null;
      S.scrollToToken = false;
    }
  }
  const auditOptionLabel = (r) => {
    const base = txt`s${r.step ?? "?"} \u00b7 ${r.rollout_id ?? txt`row ${r.i}`}`;
    const missingSuffix = !isAuditBundled(S.run, r.i) ? " (not in export)" : "";
    const sm = isObj(r.audit_summary) ? r.audit_summary : null;
    if (sm && isNum(sm.max_abs_diff)) {
      const useK3 = S.auditSort === "k3_kl" && isNum(sm.k3_spike_pos);
      const spSeg = useK3 ? sm.k3_spike_seg : sm.spike_seg;
      const spPos = useK3 ? sm.k3_spike_pos : sm.spike_pos;
      const segTag = auditSegCount(r) > 1 && isNum(spSeg) ? txt`seg ${spSeg + 1} ` : "";
      const tok = !useK3 && sm.spike_token != null ? clip(visibleToken(sm.spike_token), 12) : "";
      const at = spPos != null ? txt` \u00b7 ${segTag}${tok ? txt`"${tok}" ` : ""}@${spPos}` : "";
      const k3Part = isNum(sm.k3_kl) ? txt` \u00b7 k3 ${num(sm.k3_kl, 3)}` : "";
      const misPart = isNum(sm.mis_masked) ? txt` \u00b7 MIS ${num(sm.mis_masked)}` : "";
      return txt`${base} \u00b7 max|\u0394| ${num(sm.max_abs_diff, 3)}${k3Part}${misPart}${at}${missingSuffix}`;
    }
    return txt`${base} \u00b7 ${r.reward != null ? txt`reward ${num(r.reward)}` : String(r.status ?? "")}${r.num_segments > 1 ? txt` \u00b7 ${r.num_segments} segments` : ""}${missingSuffix}`;
  };
  const auditOptionsHtml = (audited) => audited.map((r) =>
    `<option value="${esc(r.i)}"${r.i === S.sel ? " selected" : ""}>${esc(auditOptionLabel(r))}</option>`).join("");
  const auditStepOptionsHtml = (steps, current) => `${optionHtml("", "All steps", current)}${steps.map((s) => optionHtml(s, txt`Step ${s}`, current)).join("")}`;
  const auditSortOptionsHtml = (current) => AUDIT_SORTS.map(([id, label]) => optionHtml(id, label, current)).join("");
  const auditSegsHtml = (light, segCount) => `<div class="switch">${Array.from({ length: segCount }, (_, s) =>
    `<button data-act="seg" data-seg="${esc(s)}" aria-pressed="${s === S.seg}"${arr(light.audit).includes(s) ? "" : " disabled"}>Segment ${esc(s + 1)}/${esc(segCount)}</button>`).join("")}</div>`;
  const auditModesHtml = () => `<div class="switch">${MODES.map(([id, label]) =>
    `<button data-act="mode" data-mode="${esc(id)}" aria-pressed="${id === S.mode}">${esc(label)}</button>`).join("")}</div>`;
  const auditStepNoteHtml = (shownCount, totalCount) => totalCount > shownCount
    ? `<span class="small">showing top ${esc(shownCount)} of ${esc(totalCount)} audited</span>`
    : `<span class="small">${esc(totalCount)} audited rollout(s)</span>`;

  const isActionToken = (row, i) => {
    if (Array.isArray(row.action_mask)) {
      const m = row.action_mask[i];
      return m === true || (isNum(m) && m !== 0);
    }
    return Array.isArray(row.behavior_logprobs) && row.behavior_logprobs[i] != null;
  };
  const isTruthyFlag = (v) => v === true || (isNum(v) && v !== 0);
  const rawTokenAt = (row, i) => {
    if (Array.isArray(row.token_texts) && row.token_texts[i] != null) return String(row.token_texts[i]);
    const ids = arr(row.token_ids);
    return txt`#${ids[i]}`;
  };

  function readTokenStats(row) {
    const st = isObj(row?.stats) ? row.stats : {};
    const ids = arr(row?.token_ids);
    const n = isNum(st.n) ? st.n : ids.length;
    const deltas = arr(st.deltas);
    const k3s = arr(st.k3s);
    const ratios = Array.isArray(row?.ratios) ? row.ratios : arr(st.ratios);
    const mapOutlier = (it) => ({
      pos: it.pos, tokenId: ids[it.pos], raw: rawTokenAt(row, it.pos),
      q: it.q, p: it.p, delta: it.delta, absDiff: it.abs_diff, k3: it.k3, ratio: it.ratio, mis: Boolean(it.mis),
    });
    const outliersAbs = arr(st.outliers_abs).filter(isObj).map(mapOutlier);
    const outliersK3 = arr(st.outliers_k3).filter(isObj).map(mapOutlier);
    const abs1Positions = [];
    const abs3Positions = [];
    for (let i = 0; i < deltas.length; i += 1) {
      if (!isNum(deltas[i])) continue;
      const a = Math.abs(deltas[i]);
      if (a >= DRIFT_MID) abs1Positions.push(i);
      if (a >= DRIFT_HIGH) abs3Positions.push(i);
    }
    const misPositions = arr(st.mis_positions).filter(isNum);
    return {
      n,
      sampled: isNum(st.sampled) ? st.sampled : 0,
      trained: isNum(st.trained) ? st.trained : 0,
      active: isNum(st.active) ? st.active : 0,
      masked: isNum(st.masked) ? st.masked : misPositions.length,
      worstAbs: isNum(st.max_abs_diff) ? st.max_abs_diff : 0,
      meanK3: isNum(st.mean_k3) ? st.mean_k3 : null,
      countAbs1: isNum(st.count_abs1) ? st.count_abs1 : abs1Positions.length,
      countAbs3: isNum(st.count_abs3) ? st.count_abs3 : abs3Positions.length,
      topAbsPos: isNum(st.top_abs_pos) ? st.top_abs_pos : null,
      topK3Pos: isNum(st.top_k3_pos) ? st.top_k3_pos : null,
      misPositions, abs1Positions, abs3Positions,
      outliersAbs, outliersK3, deltas, k3s, ratios,
    };
  }

  function spikePositions(stats) {
    if (!stats) return [];
    if (S.auditFilter === "abs1") return stats.abs1Positions;
    if (S.auditFilter === "abs3") return stats.abs3Positions;
    if (S.auditFilter === "mis") return stats.misPositions;
    const base = S.outlierSort === "k3" ? stats.outliersK3 : stats.outliersAbs;
    return base.map((it) => it.pos).sort((a, b) => a - b);
  }

  function spikeCounterText(stats, focused) {
    const spikeList = spikePositions(stats);
    if (!spikeList.length) return "0 spikes";
    const idx = focused != null ? spikeList.indexOf(focused) : -1;
    return idx >= 0 ? txt`${idx + 1} / ${spikeList.length}` : txt`\u2013 / ${spikeList.length}`;
  }

  const tokenPillHtml = (raw, tokenId) => {
    const wsCls = isWhitespaceOrEmpty(raw) ? " ws" : "";
    const idPart = tokenId != null ? `<span class="tok-id">id=${esc(tokenId)}</span>` : "";
    return `<span class="tok-pill${wsCls}">${esc(visibleToken(raw))}</span>${idPart}`;
  };

  function tokenContextHtml(row, pos) {
    const n = arr(row.token_ids).length;
    const clean = (s) => String(s).replace(/\n/g, "\u21b5").replace(/\r/g, "\u240d").replace(/\t/g, "\u21e5");
    let left = "", right = "";
    for (let j = pos - 1; j >= 0 && left.length <= CONTEXT_CHARS; j -= 1) left = clean(rawTokenAt(row, j)) + left;
    if (left.length > CONTEXT_CHARS) left = txt`\u2026${left.slice(-CONTEXT_CHARS)}`;
    for (let j = pos + 1; j < n && right.length <= CONTEXT_CHARS; j += 1) right += clean(rawTokenAt(row, j));
    if (right.length > CONTEXT_CHARS) right = txt`${right.slice(0, CONTEXT_CHARS)}\u2026`;
    const mid = visibleToken(rawTokenAt(row, pos));
    return `<span class="ctx-side">${esc(left)}</span><mark class="ctx-hit">${esc(mid)}</mark><span class="ctx-side">${esc(right)}</span>`;
  }

  const signedDeltaHtml = (delta) => {
    if (!isNum(delta)) return "\u2013";
    const deltaCls = delta < 0 ? "delta-neg" : delta > 0 ? "delta-pos" : "";
    const text = delta > 0 ? txt`+${num(delta, 4)}` : num(delta, 4);
    return deltaCls ? `<span class="${deltaCls}">${esc(text)}</span>` : esc(text);
  };

  function matchesAuditFilter(it) {
    if (S.auditFilter === "abs1") return isNum(it.absDiff) && it.absDiff >= DRIFT_MID;
    if (S.auditFilter === "abs3") return isNum(it.absDiff) && it.absDiff >= DRIFT_HIGH;
    if (S.auditFilter === "mis") return Boolean(it.mis);
    return true;
  }

  function outliersHtml(row, stats) {
    const rawOutliers = S.outlierSort === "k3" ? stats.outliersK3 : stats.outliersAbs;
    if (!rawOutliers.length) return "";
    const outlierItems = S.auditFilter === "all" ? rawOutliers : rawOutliers.filter(matchesAuditFilter);
    const rowsHtml = outlierItems.length
      ? outlierItems.map((it, idx) => `<tr class="outlier-row" tabindex="0" data-act="focustoken" data-pos="${esc(it.pos)}"` +
          ` aria-current="${it.pos === S.focusedToken ? "true" : "false"}">` +
          `<td class="num muted">${esc(idx + 1)}</td><td class="num mono">${esc(it.pos)}</td>` +
          `<td>${tokenPillHtml(it.raw, it.tokenId)}</td>` +
          `<td class="num mono">${num(it.q, 4)}</td><td class="num mono">${num(it.p, 4)}</td>` +
          `<td class="num mono">${signedDeltaHtml(it.delta)}</td>` +
          `<td class="num mono">${num(it.k3, 4)}</td><td class="num mono">${num(it.ratio, 4)}</td>` +
          `<td>${it.mis ? `<span class="flag gold">MIS</span>` : `<span class="muted">\u2013</span>`}</td>` +
          `<td class="ctx-cell">${tokenContextHtml(row, it.pos)}</td></tr>`).join("")
      : `<tr><td colspan="10" class="muted">No top outliers match this filter (${esc(spikePositions(stats).length)} match in stream).</td></tr>`;
    const openAttr = isDetailOpen("audit-outliers", true) ? " open" : "";
    const absLabel = S.outlierSort === "abs_diff" ? "\u0394 (|\u0394| \u25bc)" : "\u0394 (|\u0394|)";
    const k3Arrow = S.outlierSort === "k3" ? " \u25bc" : "";
    const outlierTitle = S.auditFilter === "all"
      ? `Top ${esc(outlierItems.length)} Outliers`
      : `Top Outliers (${esc(outlierItems.length)}/${esc(rawOutliers.length)} match)`;
    return `<details class="outliers" data-k="audit-outliers"${openAttr}><summary>` +
      `<span>${outlierTitle}</span>` +
      `<span class="small">click a row to jump &amp; highlight in stream</span></summary>` +
      `<div class="outliers-scroll"><table><thead><tr><th class="num">#</th><th class="num">pos</th><th>token</th>` +
      `<th class="num">infer</th><th class="num">train</th>` +
      `<th class="num"><button data-act="osort" data-osort="abs_diff" aria-pressed="${S.outlierSort === "abs_diff" ? "true" : "false"}">${esc(absLabel)}</button></th>` +
      `<th class="num"><button data-act="osort" data-osort="k3" aria-pressed="${S.outlierSort === "k3" ? "true" : "false"}">K3 KL${esc(k3Arrow)}</button></th>` +
      `<th class="num">ratio</th><th>MIS</th><th>context</th></tr></thead>` +
      `<tbody>${rowsHtml}</tbody></table></div></details>`;
  }

  function tokenInspectorHtml(row, pos) {
    const ids = arr(row?.token_ids);
    if (!row || pos == null || !Number.isInteger(pos) || pos < 0 || pos >= ids.length) {
      return `<div class="token-inspector empty-insp">Click any outlier row or token in the stream (or Prev / Next spike) to inspect full logprob details here.</div>`;
    }
    const at = (name) => Array.isArray(row[name]) ? row[name][pos] : null;
    const raw = Array.isArray(row.token_texts) && row.token_texts[pos] != null ? String(row.token_texts[pos]) : null;
    const escapedRepr = raw != null ? JSON.stringify(raw) : "(not logged)";
    const action = isActionToken(row, pos);
    const maskRaw = Array.isArray(row.action_mask) ? row.action_mask[pos] : (action ? 1 : 0);
    const q = at("behavior_logprobs"), p = at("trainer_logprobs");
    const st = isObj(row.stats) ? row.stats : {};
    const delta = Array.isArray(st.deltas) && isNum(st.deltas[pos]) ? st.deltas[pos] : null;
    const k3 = Array.isArray(st.k3s) && isNum(st.k3s[pos]) ? st.k3s[pos] : null;
    const ratio = isNum(at("ratios")) ? at("ratios")
      : (Array.isArray(st.ratios) && isNum(st.ratios[pos]) ? st.ratios[pos] : null);
    const misRaw = at("mis_masked");
    const misLabel = misRaw == null ? "\u2013" : isTruthyFlag(misRaw) ? "yes" : "no";
    const span = tokenVersion(versionSpans(row), pos);
    const verLabel = span ? txt`v${span.policy_version}${span.stale_masked ? " (stale-masked)" : ""}` : "\u2013";
    return `<div class="token-inspector"><div class="insp-head"><b>Selected Token</b>` +
      `${tokenPillHtml(raw ?? txt`#${ids[pos]}`, ids[pos])}` +
      `<span class="mono small">${esc(escapedRepr)}</span>` +
      `<span class="badge ${action ? "info" : ""}">${esc(action ? "sampled" : "prompt")}</span>` +
      `${isTruthyFlag(misRaw) ? `<span class="badge warn">MIS masked</span>` : ""}</div>` +
      `<div class="insp-grid">` +
      `<span>pos <b>${esc(pos)}</b></span>` +
      `<span>token_id <b>${esc(ids[pos] ?? "\u2013")}</b></span>` +
      `<span>action_mask <b>${esc(maskRaw ?? "\u2013")}</b></span>` +
      `<span>weight <b>${num(at("weights"), 5)}</b></span>` +
      `<span>infer logp <b>${num(q, 5)}</b></span>` +
      `<span>train logp <b>${num(p, 5)}</b></span>` +
      `<span>\u0394logp <b>${signedDeltaHtml(delta)}</b></span>` +
      `<span>k3_kl <b>${num(k3, 5)}</b></span>` +
      `<span>ratio <b>${num(ratio, 5)}</b></span>` +
      `<span>MIS masked <b>${esc(misLabel)}</b></span>` +
      `<span>policy <b>${esc(verLabel)}</b></span>` +
      `</div></div>`;
  }

  function auditFilterBarHtml(stats) {
    if (!stats) return "";
    const counts = { all: stats.active, abs1: stats.countAbs1, abs3: stats.countAbs3, mis: stats.masked };
    const chipsHtml = AUDIT_FILTERS.map(([id, label]) =>
      `<button class="fchip" data-act="af" data-af="${esc(id)}" aria-pressed="${S.auditFilter === id ? "true" : "false"}">` +
      `${esc(label)}<span class="cnt">${num(counts[id])}</span></button>`).join("");
    const spikes = spikePositions(stats);
    const dis = spikes.length ? "" : " disabled";
    return `<div class="audit-controls"><div class="chip-bar" role="group" aria-label="Token filter">${chipsHtml}</div>` +
      `<div class="spike-nav">` +
      `<button class="btn mini" data-act="spikenav" data-dir="prev"${dis}><kbd>\u2190</kbd> Prev spike</button>` +
      `<span class="small mono" data-part="a-spikepos">${esc(spikeCounterText(stats, S.focusedToken))}</span>` +
      `<button class="btn mini" data-act="spikenav" data-dir="next"${dis}>Next spike <kbd>\u2192</kbd></button></div></div>`;
  }

  function scrollFocusedToken(container) {
    if (S.focusedToken == null || !container) return;
    const tokensEl = container.querySelector?.(".tokens");
    const target = tokensEl?.querySelector?.(txt`[data-t="${S.focusedToken}"]`)
      || container.querySelector?.(txt`.tokens [data-t="${S.focusedToken}"]`);
    if (target && tokensEl) {
      centerInContainer(tokensEl, target);
      S.scrollToToken = false;
    }
  }

  function focusToken(pos, shouldScroll = false) {
    S.focusedToken = pos;
    hideTip();
    const root = $("page").querySelector?.('[data-view="audit"]');
    if (root && S.token) {
      for (const prevEl of root.querySelectorAll(".tokens .tk-focus")) toggleClass(prevEl, "tk-focus", false);
      const tokensEl = root.querySelector(".tokens");
      const target = pos != null ? root.querySelector(txt`.tokens [data-t="${pos}"]`) : null;
      if (target) {
        void target.offsetWidth;  // replay pulse animation even when re-focusing the same token
        toggleClass(target, "tk-focus", true);
        if (shouldScroll && tokensEl) centerInContainer(tokensEl, target);
      }
      for (const rowEl of root.querySelectorAll(".outlier-row")) {
        rowEl.setAttribute("aria-current", pos != null && rowEl.dataset.pos === String(pos) ? "true" : "false");
      }
      const activeOutlier = pos != null ? root.querySelector('.outlier-row[aria-current="true"]') : null;
      if (activeOutlier) keepInContainer(root.querySelector(".outliers-scroll"), activeOutlier);
      const inspEl = root.querySelector('[data-part="a-inspector"]');
      if (inspEl) inspEl.innerHTML = tokenInspectorHtml(S.token, S.focusedToken);
      const posEl = root.querySelector('[data-part="a-spikepos"]');
      if (posEl) posEl.textContent = spikeCounterText(S.tokenStats, S.focusedToken);
      syncAuditLayout(root);
    }
    writeUrl();
  }

  function auditContent(data) {
    if (data == null) { S.token = null; S.tokenStats = null; return `<div class="empty">Reading\u2026</div>`; }
    const row = !isObj(data) || data.missing ? null : arr(data.segments).filter(isObj).find((r) => r.segment_index === S.seg);
    if (!row) {
      S.token = null; S.tokenStats = null;
      return `<div class="empty">This segment's token audit is ${esc((isObj(data) && data.missing) || "missing")}.</div>`;
    }
    S.token = row;
    return auditBody(row);
  }

  function auditSnapshot(auditIndex) {
    const audited = arr(auditIndex.rollouts).filter((r) => arr(r.audit).length);
    const steps = arr(auditIndex.steps).filter(isNum);
    const allSteps = S.auditStep !== "" && !steps.some((s) => String(s) === S.auditStep)
      ? [...steps, Number(S.auditStep)].filter(isNum).sort((a, b) => a - b) : steps;
    if (!audited.length && !steps.length && S.auditStep === "") return null;
    if (!audited.length) {
      return {
        emptyStep: true, audited: [], steps: allSteps, total: 0, light: null, data: null, segCount: 1,
        stepsSig: JSON.stringify([allSteps, S.auditStep]),
        sortSig: S.auditSort,
        pickerSig: "empty",
        segsSig: "empty",
        modesSig: S.mode,
        noteSig: JSON.stringify([0, 0, S.auditStep]),
        bodySig: txt`empty:${S.auditStep}`,
      };
    }
    const cachedKey = S.sel != null ? txt`${S.run}:${S.sel}` : "";
    let light = S.sel != null
      ? audited.find((r) => r.i === S.sel) || own(S.auditLight, cachedKey) || null
      : null;
    if (light && S.auditStep !== "" && intStepOf(light.step) !== Number(S.auditStep)) light = null;
    if (!light || !arr(light.audit).length) {
      light = audited[0];
      S.sel = light.i;
      applySpikeTarget(light, S.autoFocusSpike);
      S.autoFocusSpike = false;
    } else if (S.autoFocusSpike) {
      applySpikeTarget(light, true);
      S.autoFocusSpike = false;
    }
    S.auditLight[txt`${S.run}:${light.i}`] = light;
    if (!arr(light.audit).includes(S.seg)) S.seg = light.audit[0];
    const topAudited = audited.slice(0, LIST_LIMIT);
    const pickerList = topAudited.some((r) => r.i === light.i) ? topAudited : [light, ...topAudited];
    const key = txt`${S.run}:${S.sel}`;
    if (!(key in S.audit)) {
      S.audit[key] = null;
      api("audit", { run: S.run, i: S.sel }).then((data) => { S.audit[key] = data; },
        (error) => { S.audit[key] = { missing: String(error.message || error) }; }).then(() => render());
    }
    const data = S.audit[key];
    const segCount = auditSegCount(light);
    const row = !isObj(data) || data.missing ? null : arr(data.segments).filter(isObj).find((r) => r.segment_index === S.seg);
    const dataState = data == null ? "p" : data.missing ? txt`m:${data.missing}` : row ? txt`d:${arr(row.token_ids).length}` : "x";
    const total = isNum(auditIndex.total) ? auditIndex.total : audited.length;
    return {
      emptyStep: false, audited: pickerList, steps: allSteps, total, light, data, segCount,
      stepsSig: JSON.stringify([allSteps, S.auditStep]),
      sortSig: S.auditSort,
      pickerSig: JSON.stringify([S.sel, S.auditSort, pickerList.map((r) => [r.i, r.audit_summary?.max_abs_diff ?? null])]),
      segsSig: JSON.stringify([S.sel, S.seg, segCount, arr(light.audit)]),
      modesSig: S.mode,
      noteSig: JSON.stringify([pickerList.length, total, S.auditStep]),
      bodySig: JSON.stringify([S.run, S.sel, S.seg, S.mode, S.auditFilter, S.outlierSort, dataState]),
    };
  }

  function patchAudit(page, snap, fromAuto) {
    const root = page.querySelector?.('[data-view="audit"]');
    const auditIndex = S.auditIndex[S.run];
    const expectedQKey = txt`${S.auditStep}|${S.auditSort}`;
    if (!root || !auditIndex || !S.view || S.view.tab !== "audit" || S.view.run !== S.run) return false;
    if (auditIndex.qKey !== expectedQKey) return true;  // wait for in-flight query; never consume autoFocusSpike on stale list
    const state = auditSnapshot(auditIndex);
    if (!state) return false;
    const prev = S.view;
    const stepSelect = root.querySelector("#audit-step");
    if (stepSelect && state.stepsSig !== prev.stepsSig) {
      const focusedStep = fromAuto && document.activeElement === stepSelect && S.blurred !== stepSelect;
      if (!focusedStep) {
        stepSelect.innerHTML = auditStepOptionsHtml(state.steps, S.auditStep);
        stepSelect.value = S.auditStep;
        prev.stepsSig = state.stepsSig;
        prev.staleSelect = false;
      } else {
        const haveSteps = new Set(Array.from(stepSelect.children || [], (o) => o.value));
        for (const s of state.steps) {
          const val = String(s);
          if (!haveSteps.has(val)) { insertOption(stepSelect, val, txt`Step ${s}`); haveSteps.add(val); }
        }
        stepSelect.value = S.auditStep;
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
    const sortSelect = root.querySelector("#audit-sort");
    if (sortSelect && !fromAuto && sortSelect.value !== S.auditSort) sortSelect.value = S.auditSort;
    const rolloutSelect = root.querySelector("#audit-rollout");
    if (rolloutSelect && state.pickerSig !== prev.pickerSig) {
      const focusedRollout = fromAuto && document.activeElement === rolloutSelect && S.blurred !== rolloutSelect;
      if (!focusedRollout) {
        rolloutSelect.innerHTML = state.emptyStep ? `<option value="">no audited rollouts</option>` : auditOptionsHtml(state.audited);
        if (!state.emptyStep) rolloutSelect.value = String(S.sel);
        prev.pickerSig = state.pickerSig;
        prev.staleSelect = false;
      } else if (!state.emptyStep) {
        const orderedAudited = state.audited;
        const haveRollouts = new Set(Array.from(rolloutSelect.children || [], (o) => o.value));
        const firstOption = (rolloutSelect.children && rolloutSelect.children[0]) || null;
        for (const r of orderedAudited) {
          const val = String(r.i);
          if (!haveRollouts.has(val)) { insertOption(rolloutSelect, val, auditOptionLabel(r), firstOption); haveRollouts.add(val); }
        }
        rolloutSelect.value = String(S.sel);
        const expectedRollouts = orderedAudited.map((r) => String(r.i));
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
      segsEl.innerHTML = state.emptyStep ? "" : auditSegsHtml(state.light, state.segCount);
      prev.segsSig = state.segsSig;
    }
    const noteEl = root.querySelector('[data-part="a-note"]');
    if (noteEl && state.noteSig !== prev.noteSig) {
      noteEl.innerHTML = auditStepNoteHtml(state.audited.length, state.total);
      prev.noteSig = state.noteSig;
    }
    const openBtn = root.querySelector('[data-part="a-open"]');
    if (openBtn) {
      openBtn.dataset.i = state.emptyStep ? "" : String(S.sel);
      openBtn.disabled = Boolean(state.emptyStep);
    }
    const modesEl = root.querySelector('[data-part="a-modes"]');
    if (modesEl && state.modesSig !== prev.modesSig) {
      modesEl.innerHTML = auditModesHtml();
      prev.modesSig = state.modesSig;
    }
    const bodyEl = root.querySelector('[data-part="a-body"]');
    if (bodyEl && state.bodySig !== prev.bodySig) {
      const winX = window.scrollX || 0, winY = window.scrollY || 0;
      if (state.emptyStep) { S.token = null; S.tokenStats = null; }
      bodyEl.innerHTML = state.emptyStep
        ? `<div class="empty">No audited rollouts for Step ${esc(S.auditStep)}. Pick another step or All steps.</div>`
        : auditContent(state.data);
      const controlsEl = root.querySelector('[data-part="a-controls"]');
      if (controlsEl) controlsEl.innerHTML = state.emptyStep ? "" : auditFilterBarHtml(S.tokenStats);
      syncAuditLayout(root);
      if (fromAuto) window.scrollTo?.(winX, winY);
      else if (S.scrollToToken && S.focusedToken != null) scrollFocusedToken(root);
      prev.bodySig = state.bodySig;
    }
    return true;
  }

  function audit(snap) {
    const auditIndex = S.auditIndex[S.run];
    const expectedQKey = txt`${S.auditStep}|${S.auditSort}`;
    if (!auditIndex || auditIndex.qKey !== expectedQKey) { S.view = null; return `<div class="empty">Reading the rollouts\u2026</div>`; }
    const state = auditSnapshot(auditIndex);
    if (!state) {
      S.view = null;
      return `<div class="empty"><h3>No token-level data in this run</h3><p>The token audit reads <code>token_audit.jsonl</code>, ` +
        `which this run did not write. It is optional: a recipe adds it with ` +
        `<code>writer.log_token_audit(token_audit_row(trajectory, segment_idx, step=step, weights=..., trainer_logprobs=...))</code> ` +
        `from <code>mint_cookbook.obs.records</code>, for the segments it wants to inspect.</p>` +
        `<p>The Trajectories tab still shows every logged rollout.</p></div>`;
    }
    if (state.emptyStep) { S.token = null; S.tokenStats = null; }
    const body = state.emptyStep
      ? `<div class="empty">No audited rollouts for Step ${esc(S.auditStep)}. Pick another step or All steps.</div>`
      : auditContent(state.data);
    const stepPicker = `<span class="select"><select id="audit-step" aria-label="Step">${auditStepOptionsHtml(state.steps, S.auditStep)}</select></span>`;
    const sortPicker = `<span class="select"><select id="audit-sort" aria-label="Sort">${auditSortOptionsHtml(S.auditSort)}</select></span>`;
    const picker = `<span class="select audit-rollout-wrap"><select id="audit-rollout" aria-label="Rollout">` +
      `${state.emptyStep ? `<option value="">no audited rollouts</option>` : auditOptionsHtml(state.audited)}</select></span>`;
    const bar = `<div class="audit-sticky"><div class="toolbar audit-bar">${stepPicker}${sortPicker}${picker}` +
      `<span data-part="a-segs">${state.emptyStep ? "" : auditSegsHtml(state.light, state.segCount)}</span>` +
      `<span data-part="a-note">${auditStepNoteHtml(state.audited.length, state.total)}</span><div class="grow"></div>` +
      `<button class="btn" data-act="open" data-part="a-open" data-i="${esc(state.emptyStep ? "" : S.sel)}"${state.emptyStep ? " disabled" : ""}>Open trajectory</button></div>` +
      `<div class="toolbar audit-bar"><span data-part="a-modes">${auditModesHtml()}</span>` +
      `<span data-part="a-controls">${state.emptyStep ? "" : auditFilterBarHtml(S.tokenStats)}</span><div class="grow"></div>` +
      `<span class="kbd-hint"><kbd>\u2191</kbd><kbd>\u2193</kbd> rollout \u00b7 <kbd>\u2190</kbd><kbd>\u2192</kbd> spike \u00b7 <kbd>[</kbd><kbd>]</kbd> seg \u00b7 <kbd>m</kbd> mode \u00b7 <button class="kbd-help" data-act="help" title="Keyboard shortcuts"><kbd>?</kbd> help</button></span></div></div>`;
    S.view = {
      tab: "audit", run: S.run,
      stepsSig: state.stepsSig, sortSig: state.sortSig, pickerSig: state.pickerSig,
      segsSig: state.segsSig, modesSig: state.modesSig, noteSig: state.noteSig, bodySig: state.bodySig,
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
    const stats = readTokenStats(row);
    S.tokenStats = stats;
    if (S.autoFocusSegSpike) {
      const segPeak = S.auditSort === "k3_kl" ? (stats.topK3Pos ?? stats.topAbsPos) : stats.topAbsPos;
      if (isNum(segPeak)) {
        S.focusedToken = segPeak;
        S.scrollToToken = true;
      }
      S.autoFocusSegSpike = false;
    }
    const misSet = new Set(stats.misPositions);
    const filtering = S.auditFilter !== "all";
    const spans = [];
    for (let i = 0; i < n; i += 1) {
      const action = isActionToken(row, i);
      const span = tokenVersion(policySpans, i);
      const classes = ["tk", action ? "act" : "prompt"];
      let background = "";
      const weight = at("weights", i), ratio = stats.ratios[i];
      const delta = stats.deltas[i];
      const absDiff = isNum(delta) ? Math.abs(delta) : null;
      const mis = misSet.has(i);
      const isPeak = stats.topAbsPos === i && stats.worstAbs > 0;
      const isFocused = S.focusedToken === i;
      if (S.mode === "weight" && action) {
        if (isNum(weight) && weight > 0) background = mix("var(--accent)", 0.15 + 0.4 * weight / maxWeight);
        else classes.push("off");
      } else if (S.mode === "drift" && absDiff != null) {
        if (absDiff < DRIFT_MID) {
          background = mix("var(--red)", 0.04 + 0.28 * (absDiff / DRIFT_MID));
        } else if (absDiff < DRIFT_HIGH) {
          background = mix("var(--red)", 0.4 + 0.22 * ((absDiff - DRIFT_MID) / (DRIFT_HIGH - DRIFT_MID)));
          classes.push("drift-mid");
        } else {
          background = mix("var(--red)", 0.74 + 0.14 * Math.min((absDiff - DRIFT_HIGH) / 7.0, 1));
          classes.push("drift-high");
        }
        if (isPeak) classes.push("drift-peak");
      } else if (S.mode === "ratio" && action && isNum(ratio)) {
        const log = Math.log(Math.max(ratio, 1e-9));
        background = mix(log < 0 ? "var(--s1)" : "var(--s8)", 0.05 + 0.7 * Math.min(Math.abs(log) / RATIO_CAP, 1));
        if (mis) classes.push("mis");
      } else if (S.mode === "version" && action && span) {
        background = mix(`var(--s${versions.indexOf(span.policy_version) % SLOTS + 1})`, 0.34);
        if (span.stale_masked) classes.push("stale");
      }
      if (filtering) {
        const matched = S.auditFilter === "abs1" ? (absDiff != null && absDiff >= DRIFT_MID)
          : S.auditFilter === "abs3" ? (absDiff != null && absDiff >= DRIFT_HIGH)
          : S.auditFilter === "mis" ? mis : true;
        classes.push(matched ? "tk-match" : "tk-dim");
      }
      if (isFocused) classes.push("tk-focus");
      const raw = Array.isArray(row.token_texts) ? String(row.token_texts[i]) : txt`#${ids[i]} `;
      const abnormal = (absDiff != null && absDiff >= DRIFT_MID) || mis || isPeak || isFocused;
      let text = raw, lineBreak = "";
      if (/^<\|.*\|>$|^<\/?[A-Za-z_]+>$/.test(raw)) classes.push("sp");
      else if (raw === "") { text = "\u2205"; classes.push("ctl"); classes.push("tk-vis"); }
      else if (raw === "\n") { text = "\u21b5"; lineBreak = "\n"; classes.push("ctl"); if (abnormal) classes.push("tk-vis"); }
      else if (/^\s+$/.test(raw)) {
        text = raw.replace(/ /g, abnormal ? "\u2423" : "\u00b7").replace(/\t/g, abnormal ? "\u21e5" : "\u2192").replace(/\n/g, "\u21b5");
        classes.push("ws");
        if (abnormal) classes.push("tk-vis");
      } else if (/[\u0000-\u0008\u000b-\u001f\u007f]/.test(raw)) {
        text = raw.replace(/[\u0000-\u001f\u007f]/g, (c) => txt`\\x${c.charCodeAt(0).toString(16).padStart(2, "0")}`);
        classes.push("ctl");
      }
      spans.push(`<span class="${classes.join(" ")}" data-t="${esc(i)}" data-act="focustoken" data-pos="${esc(i)}" data-src="token" tabindex="0"${background ? ` style="background:${background}"` : ""}>${esc(text)}</span>${lineBreak}`);
    }
    const band = row.mask_low != null || row.mask_high != null
      ? `MIS band [${esc(row.mask_low ?? "0")}, ${esc(row.mask_high ?? "\u221e")}]` : "no MIS band configured";
    const ramp = (color, low, high, shares = [0.1, 0.3, 0.5, 0.75]) =>
      `<span class="ramp">${esc(low)}${shares.map((s) => `<i style="background:${mix(color, s)}"></i>`).join("")}${esc(high)}</span>`;
    const legend = S.mode === "weight"
      ? `<span>${ramp("var(--accent)", "weight low", "high")}</span><span><i class="tk off" style="width:14px;height:10px"></i>sampled, weight 0 (not in the loss)</span><span class="muted">grey text: prompt / observation tokens</span>`
      : S.mode === "drift"
        ? `<span>${ramp("var(--red)", "|log p \u2212 log q| 0", txt`\u2265 ${DRIFT_HIGH} nat`)}</span>` +
          `<span><span class="tk drift-mid">1..3</span> nat</span>` +
          `<span><span class="tk drift-high">\u2265 3</span> nat</span>` +
          `<span><span class="tk drift-peak">peak</span> top-1 spike</span>` +
          `<span class="muted">p: trainer logprob \u00b7 q: sampler logprob</span>`
        : S.mode === "ratio"
          ? `<span>${ramp("var(--s1)", "ratio \u2264 1/4", "", [0.75, 0.5, 0.3, 0.1])}${ramp("var(--s8)", " 1 ", "ratio \u2265 4")}</span>` +
            `<span><i class="tk mis" style="width:14px;height:10px"></i>MIS masked \u00b7 ${band}</span>`
          : versions.map((v) => `<span><i style="background:${mix(`var(--s${versions.indexOf(v) % SLOTS + 1})`, 0.5)}"></i>policy v${esc(v)}</span>`).join("") +
            `<span><span class="tk stale">abc</span>&nbsp;stale-masked span</span>`;
    const missing = S.mode !== "weight" && S.mode !== "version" && !Array.isArray(row.trainer_logprobs)
      ? `<p class="small">This segment was logged without trainer logprobs, so there is no drift or ratio to colour.</p>` : "";
    const outliersTableHtml = outliersHtml(row, stats);
    const inspectorHtml = tokenInspectorHtml(row, S.focusedToken);
    return `<div class="audit-grid"><div class="audit-left">` +
      `<div data-part="a-inspector">${inspectorHtml}</div>${outliersTableHtml}` +
      `</div><div class="audit-right">` +
      `<div class="audit-stats"><span><b>${esc(row.rollout_id)}</b> \u00b7 step ${esc(row.step)} \u00b7 segment ` +
      `${esc(isNum(row.segment_index) ? row.segment_index + 1 : "?")}/${esc(row.num_segments ?? "?")}</span>` +
      `<span><b>${num(n)}</b> tokens</span><span><b>${num(stats.sampled)}</b> sampled</span><span><b>${num(stats.trained)}</b> in the loss</span>` +
      `<span><b>${num(stats.masked)}</b> MIS masked</span><span>max |\u0394 logprob| <b>${num(stats.worstAbs)}</b></span>` +
      `${stats.meanK3 != null ? `<span>k3_kl <b>${num(stats.meanK3, 4)}</b></span>` : ""}</div>` +
      `<div class="legend" style="margin-bottom:10px">${legend}</div>${missing}<div class="tokens" data-scroll="tokens">${spans.join("")}</div>` +
      `</div></div>`;
  }

  function tokenTip(i) {
    const row = S.token;
    if (!row) return null;
    const at = (name) => Array.isArray(row[name]) ? row[name][i] : null;
    const span = tokenVersion(versionSpans(row), i);
    const action = isActionToken(row, i);
    const q = at("behavior_logprobs"), p = at("trainer_logprobs");
    const delta = Array.isArray(row.stats?.deltas) && isNum(row.stats.deltas[i]) ? row.stats.deltas[i] : null;
    const cells = [["index", i], ["text", Array.isArray(row.token_texts) ? JSON.stringify(String(row.token_texts[i])) : "(not logged)"],
      ["token_id", at("token_ids")], ["kind", action ? "sampled by the policy" : "prompt / observation"],
      ["behavior_lp", num(q, 5)], ["trainer_lp", num(p, 5)],
      ["delta (p-q)", delta != null ? num(delta, 5) : "\u2013"],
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
    closeZoom(false);
    S.run = id;
    S.cmp = S.cmp.filter((other) => other !== id);
    S.step = S.sel = S.focusedToken = null;
    S.seg = 0;
    S.auditStep = "";
    S.metricFilter = "";
    S.cmpQuery = "";
    S.asyncGantt = "lifecycle";
    S.asyncWorkersExpanded = false;
    S.tabScroll = bare();
    S.scrollToToken = false;
    S.autoFocusSpike = false;
    S.autoFocusSegSpike = false;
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

  function helpModalHtml() {
    const helpGroups = [
      ["Global", [
        ["1 \u2013 4", "Switch tabs"], ["?", "Toggle shortcuts help"],
        ["r", "Refresh now"], ["Esc", "Close overlay / blur / clear"],
      ]],
      ["Token Audit", [
        ["\u2191 / \u2193 or k / j", "Previous / next rollout"], ["\u2190 / \u2192", "Previous / next spike"],
        ["[ / ]", "Previous / next segment"], ["m / Shift+m", "Cycle coloring mode"],
        ["f", "Cycle filter chip"], ["s", "Toggle outlier sort"],
        ["t", "Open trajectory"], ["Esc", "Clear focused token"],
      ]],
      ["Trajectories", [
        ["\u2191 / \u2193 or k / j", "Prev / next rollout (Shift: \u00b110)"], ["\u2190 / \u2192", "Previous / next step"],
        ["a", "Open Token Audit"], ["t / p", "Toggle thinking / prompt"], ["/", "Focus task search"],
      ]],
      ["Timeline & Overview", [
        ["\u2190 / \u2192", "Previous / next step (Timeline)"], ["l", "Follow latest (Timeline)"],
        ["/", "Open & search All metrics (Overview)"], ["e", "Toggle EMA (Overview)"],
        ["\u2922 / Esc", "Zoom any chart or Gantt / close"],
      ]],
    ];
    const helpSections = helpGroups.map(([secTitle, secItems]) => `<div class="help-sec"><h4>${esc(secTitle)}</h4>` +
      secItems.map(([hk, hDesc]) => `<div class="help-row"><span>${esc(hDesc)}</span><kbd>${esc(hk)}</kbd></div>`).join("") +
      `</div>`).join("");
    return `<div class="help-card" role="dialog" aria-modal="true" aria-label="Keyboard shortcuts">` +
      `<div class="help-head"><h3>Keyboard shortcuts</h3><button class="btn mini" data-act="closehelp">Close <kbd>Esc</kbd></button></div>` +
      `<div class="help-grid">${helpSections}</div></div>`;
  }

  function syncHelpModal() {
    const page = $("page");
    if (!page) return;
    let modal = page.querySelector?.("#help-modal");
    if (!S.helpOpen) {
      if (modal) modal.hidden = true;
      return;
    }
    if (!modal) {
      modal = document.createElement("div");
      modal.id = "help-modal";
      modal.className = "help-backdrop";
      modal.setAttribute("data-act", "closehelp");
      page.append(modal);
    }
    modal.innerHTML = helpModalHtml();
    modal.hidden = false;
  }

  let zoomModalEl = null;

  function zoomModalAriaLabel() {
    if (!S.zoom) return "Zoomed chart";
    if (S.zoom.kind === "gantt") return "Zoomed Spans Gantt";
    if (S.zoom.kind === "chart") return txt`Zoomed ${S.zoom.key}`;
    const snap = S.snap[S.run];
    const panel = arr(snap?.overview?.panels).find((p) => isObj(p) && String(p.key) === S.zoom.key);
    return panel ? txt`Zoomed ${panel.title}` : txt`Zoomed ${S.zoom.key}`;
  }

  function zoomModalHeadHtml() {
    if (!S.zoom) return "";
    const snap = S.snap[S.run];
    const zClose = `<button class="btn mini zoom-close" data-act="closezoom" aria-label="Close zoom">\u00d7 <kbd>Esc</kbd></button>`;
    if (S.zoom.kind === "panel") {
      const ov = isObj(snap?.overview) ? snap.overview : null;
      const panel = ov ? arr(ov.panels).find((p) => isObj(p) && String(p.key) === S.zoom.key) : null;
      if (!panel) return "";
      const zBadges = arr(panel.badges).map((badge) => `<span class="badge info">${esc(badge)}</span>`).join("");
      const zEma = (panel.kind === "lines" || arr(panel.extraLines).length > 0) ? emaControlHtml() : "";
      const zLock = S.step != null
        ? `<span class="lockbox on"><b>Step ${esc(S.step)}</b> locked<button class="btn mini" data-act="latest">Unlock</button></span>`
        : "";
      return `<h3>${esc(panel.title)}</h3>${zBadges}<div class="grow"></div>${zLock}${zEma}${zClose}`;
    }
    if (S.zoom.kind === "chart") {
      const lines = metricLines(S.zoom.key);
      if (!lines.length) return "";
      const first = lines[0].points.at(-1);
      return `${pinButton(S.zoom.key)}<h3 class="mono">${esc(S.zoom.key)}</h3>` +
        `<span class="zval">${num(first[1], 4)}<em>step ${esc(first[0])}${lines.length > 1 ? ` \u00b7 ${esc(lines[0].id)}` : ""}</em></span>` +
        `<div class="grow"></div>${emaControlHtml()}${zClose}`;
    }
    if (S.zoom.kind === "gantt") {
      const step = snap ? focusStep(snap) : null;
      const gm = ganttModel(snap, step);
      if (!gm || gm.empty) return "";
      const gScale = S.zoom.ganttZoom === 2 ? 2 : S.zoom.ganttZoom === 4 ? 4 : 1;
      const zScaleSwitch = `<div class="switch" role="group" aria-label="Gantt horizontal zoom">` +
        [1, 2, 4].map((mul) => `<button data-act="gzoom" data-gzoom="${Number(mul)}" aria-pressed="${gScale === mul ? "true" : "false"}">${Number(mul)}\u00d7</button>`).join("") +
        `</div>`;
      if (gm.async) {
        const zAsyncSwitch = `<div class="switch" role="group" aria-label="Async timeline window">` +
          `<button data-act="agantt" data-agantt="lifecycle" aria-pressed="${gm.scope === "lifecycle" ? "true" : "false"}">Consumed lifecycle</button>` +
          `<button data-act="agantt" data-agantt="step" aria-pressed="${gm.scope === "step" ? "true" : "false"}">Step wall-clock</button>` +
          `<button data-act="agantt" data-agantt="run" aria-pressed="${gm.scope === "run" ? "true" : "false"}">Whole run</button></div>`;
        const zAsyncSummary = `<span class="small">${gm.scope === "run" ? "Whole run" : gm.scope === "step" ? `Step ${esc(step ?? "")} wall` : `Step ${esc(step ?? "")} lifecycle`}` +
          ` \u00b7 ${num(gm.totalRollouts)} rollout(s) \u00b7 ${num(gm.workerCount)} worker(s)</span>`;
        return `<h3>Spans</h3>${zAsyncSummary}<div class="grow"></div>${zScaleSwitch}${zAsyncSwitch}` +
          `<button class="btn mini" data-act="perfetto" title="Chrome Trace JSON: open it at ui.perfetto.dev">Download Perfetto .trace.json</button>${zClose}`;
      }
      const zModeSwitch = `<div class="switch"><button data-act="gantt" data-gantt="step" aria-pressed="${!gm.whole}">Step ${esc(step ?? "")}</button>` +
        `<button data-act="gantt" data-gantt="run" aria-pressed="${gm.whole ? "true" : "false"}">Whole run</button></div>`;
      const zSummary = `<span class="small">${gm.whole ? "Whole run" : `Step ${esc(step ?? "")}`} \u00b7 ${num(gm.count)} span(s)</span>`;
      return `<h3>Spans</h3>${zSummary}<div class="grow"></div>${zScaleSwitch}${zModeSwitch}` +
        `<button class="btn mini" data-act="perfetto" title="Chrome Trace JSON: open it at ui.perfetto.dev">Download Perfetto .trace.json</button>${zClose}`;
    }
    return "";
  }

  function zoomModalBodyHtml() {
    if (!S.zoom) return "";
    const snap = S.snap[S.run];
    if (S.zoom.kind === "panel") {
      const ov = isObj(snap?.overview) ? snap.overview : null;
      const panel = ov ? arr(ov.panels).find((p) => isObj(p) && String(p.key) === S.zoom.key) : null;
      if (!panel) return "";
      const ctx = overviewContext(ov);
      const series = arr(panel.series).filter(isObj);
      const stackOverlays = panel.kind === "stack" ? arr(panel.extraLines).filter(isObj) : [];
      if (panel.empty || (!series.length && !stackOverlays.length) || !ctx.steps.length
        || (panel.kind === "bars" && !series.some((line) => pts(line.points).length))) {
        return "";
      }
      const others = !panel.compare ? [] : ctx.ids.map((id, at) => ({
        id, at, panel: arr(S.snap[id].overview.panels).find((other) => isObj(other) && other.key === panel.key),
      })).filter((other) => isObj(other.panel));
      const extraLines = panel.kind === "lines" ? unmatchedSeries(series, others) : [];
      const twoAxes = isObj(panel.axes) && isObj(panel.axes.right);
      const zLegend = [...series, ...stackOverlays, ...extraLines].map((line) => {
        const sid = seriesId(line);
        const shownOn = !S.zoom.hidden.has(sid);
        return `<button class="zleg" data-act="zseries" data-zseries="${esc(sid)}" aria-pressed="${shownOn ? "true" : "false"}">` +
          `<i class="c${tone(line.color)}"></i><span>${esc(line.label)}</span>` +
          `${twoAxes && line.axis === "right" ? `<span class="k"> \u2192</span>` : ""}</button>`;
      }).join("");
      const zCmp = others.length ? `<div class="zcmp"><span class="k">Overlay</span>` +
        others.map((other) => `<span>${dashSwatch(other.at)}<span class="mono">${esc(other.id)}</span></span>`).join("") + `</div>` : "";
      const zFigure = panel.kind === "bars"
        ? barsSvg(panel, series, others, ZOOM_PANEL_GEOM, S.zoom.hidden)
        : plotSvg(panel, series, others, ctx, extraLines, ZOOM_PANEL_GEOM, S.zoom.hidden);
      const drillHint = panel.key === "drift"
        ? (runHasAudit() ? "Click point to inspect worst token in Token Audit" : "No token-level audit data in this run")
        : "";
      const noteText = panel.note && drillHint ? txt`${panel.note} \u00b7 ${drillHint}` : panel.note || drillHint;
      const zNote = noteText ? `<div class="pnote" title="${esc(noteText)}">${esc(noteText)}</div>` : "";
      return `<div class="zoom-legend">${zLegend}${zCmp}</div><div class="zoom-figure zoom-panel">${zFigure}</div>${zNote}`;
    }
    if (S.zoom.kind === "chart") {
      const lines = metricLines(S.zoom.key);
      if (!lines.length) return "";
      const zLegend = lines.map((line) => {
        const shownOn = !S.zoom.hidden.has(line.id);
        return `<button class="zleg" data-act="zseries" data-zseries="${esc(line.id)}" aria-pressed="${shownOn ? "true" : "false"}">` +
          `<i style="background:${esc(line.color)}"></i><span class="mono">${esc(line.id)}</span></button>`;
      }).join("");
      const zFigure = chart(S.zoom.key, lines, ZOOM_CHART_GEOM, S.zoom.hidden);
      const zNote = isMismatchChart(S.zoom.key) && runHasAudit()
        ? `<div class="pnote">Click point to inspect worst token in Token Audit</div>` : "";
      return `<div class="zoom-legend">${zLegend}</div><div class="zoom-figure zoom-chart">${zFigure}</div>${zNote}`;
    }
    if (S.zoom.kind === "gantt") {
      S.zoom.model = null;
      const step = snap ? focusStep(snap) : null;
      const zGantt = ganttChartHtml(snap, step, true);
      if (!zGantt) return "";
      const gScale = S.zoom.ganttZoom === 2 ? 2 : S.zoom.ganttZoom === 4 ? 4 : 1;
      const minWidthPct = gScale * 100;
      return `<div class="zoom-gantt-scroll"><div class="zoom-gantt-inner" style="min-width:${minWidthPct}%">${zGantt}</div></div>`;
    }
    return "";
  }

  function zoomModalCardHtml() {
    const zKind = S.zoom ? S.zoom.kind : "";
    return `<div class="zoom-card" data-zkind="${esc(zKind)}" role="dialog" aria-modal="true" aria-label="${esc(zoomModalAriaLabel())}">` +
      `<div class="zoom-head" data-part="zoom-head">${zoomModalHeadHtml()}</div>` +
      `<div class="zoom-body" data-part="zoom-body">${zoomModalBodyHtml()}</div></div>`;
  }

  function findZoomOpener(zKind, zKey, inExplorer) {
    const page = $("page");
    if (!page) return null;
    const btns = Array.from(page.querySelectorAll?.('button.zoom-btn[data-act="zoom"]') || []);
    const matches = btns.filter((b) => b.dataset.zkind === zKind && b.dataset.zkey === zKey);
    if (!matches.length) return null;
    if (matches.length > 1) {
      const preferred = matches.find((b) => Boolean(b.closest?.(".explorer")) === Boolean(inExplorer));
      if (preferred) return preferred;
    }
    return matches[0];
  }

  function captureZoomFocus(modalEl) {
    const active = document.activeElement;
    if (!active || !modalEl?.contains?.(active)) return null;
    const d = active.dataset || {};
    return {
      act: d.act ?? null,
      zseries: d.zseries ?? null,
      gantt: d.gantt ?? null,
      agantt: d.agantt ?? null,
      gzoom: d.gzoom ?? null,
      metric: d.metric ?? null,
    };
  }

  function restoreZoomFocus(modalEl, savedZoom) {
    if (!modalEl || !savedZoom || !savedZoom.act) return;
    const btns = Array.from(modalEl.querySelectorAll?.("button[data-act]") || []);
    const match = btns.find((b) => {
      const d = b.dataset || {};
      if (d.act !== savedZoom.act) return false;
      if (savedZoom.zseries != null) return d.zseries === savedZoom.zseries;
      if (savedZoom.gantt != null) return d.gantt === savedZoom.gantt;
      if (savedZoom.agantt != null) return d.agantt === savedZoom.agantt;
      if (savedZoom.gzoom != null) return d.gzoom === savedZoom.gzoom;
      if (savedZoom.metric != null) return d.metric === savedZoom.metric;
      return true;
    });
    match?.focus?.();
  }

  function openZoom(kind, key, openerEl = null) {
    const k = String(key);
    const activeEl = document.activeElement;
    const srcEl = openerEl || (activeEl && activeEl !== document.body ? activeEl : null);
    const openerInExplorer = Boolean(srcEl?.closest?.(".explorer"));
    S.zoom = {
      kind, key: k, hidden: new Set(), hoverStep: null, ganttZoom: 1,
      openerKind: kind, openerKey: k, openerInExplorer, model: null,
    };
    hideTip();
    syncZoomModal(false);
    zoomModalEl?.querySelector?.(".zoom-close")?.focus?.();
  }

  function closeZoom(shouldRestoreFocus = true) {
    if (!S.zoom) return;
    const { openerKind, openerKey, openerInExplorer } = S.zoom;
    S.zoom = null;
    hideTip();
    if (zoomModalEl) {
      zoomModalEl.hidden = true;
      zoomModalEl.innerHTML = "";
    }
    if (shouldRestoreFocus) findZoomOpener(openerKind, openerKey, openerInExplorer)?.focus?.();
  }

  function syncZoomModal(fromAuto = false) {
    if (!S.zoom) {
      if (zoomModalEl) {
        zoomModalEl.hidden = true;
        zoomModalEl.innerHTML = "";
      }
      return;
    }
    const nextHead = zoomModalHeadHtml();
    const nextBody = zoomModalBodyHtml();
    if (!nextHead || !nextBody) {
      closeZoom(false);
      return;
    }
    if (!zoomModalEl) {
      zoomModalEl = document.createElement("div");
      zoomModalEl.id = "zoom-modal";
      zoomModalEl.className = "zoom-backdrop";
      zoomModalEl.setAttribute?.("data-act", "closezoom");
      document.body?.append?.(zoomModalEl);
    }
    const existingCard = zoomModalEl.querySelector?.(".zoom-card");
    if (!existingCard || zoomModalEl.hidden || existingCard.dataset?.zkind !== S.zoom.kind) {
      zoomModalEl.innerHTML = zoomModalCardHtml();
      zoomModalEl.hidden = false;
    } else {
      const activeSliderInModal = document.activeElement?.dataset?.role === "ema-smooth"
        && zoomModalEl.contains?.(document.activeElement);
      const savedZoomFocus = activeSliderInModal ? null : captureZoomFocus(zoomModalEl);
      const scroller = zoomModalEl.querySelector?.(".zoom-gantt-scroll");
      const gScroll = scroller ? [scroller.scrollLeft || 0, scroller.scrollTop || 0] : null;
      const headEl = zoomModalEl.querySelector?.('[data-part="zoom-head"]');
      const bodyEl = zoomModalEl.querySelector?.('[data-part="zoom-body"]');
      if (activeSliderInModal || S.emaDragging) {
        patchEmaControls(activeSliderInModal ? document.activeElement : null);
      } else if (headEl && headEl.innerHTML !== nextHead) {
        headEl.innerHTML = nextHead;
      }
      if (bodyEl) bodyEl.innerHTML = nextBody;
      const nextScroller = zoomModalEl.querySelector?.(".zoom-gantt-scroll");
      if (nextScroller && gScroll) [nextScroller.scrollLeft, nextScroller.scrollTop] = gScroll;
      if (!activeSliderInModal) {
        restoreZoomFocus(zoomModalEl, savedZoomFocus);
        patchEmaControls(null);
      }
    }
    if (S.zoom && S.zoom.hoverStep != null) {
      const modalSvg = zoomModalEl.querySelector?.("svg[data-panel], svg[data-chart]");
      if (modalSvg?.dataset?.panel != null) crosshair(modalSvg, S.zoom.hoverStep);
      else if (modalSvg?.dataset?.chart != null) chartHover(modalSvg, null, S.zoom.hoverStep);
    }
  }

  function stepSpike(dir) {
    const spikeList = spikePositions(S.tokenStats);
    if (!spikeList.length) return;
    let target;
    let wrapped = false;
    if (S.focusedToken == null) {
      target = dir > 0 ? spikeList[0] : spikeList[spikeList.length - 1];
    } else if (dir > 0) {
      const nextPos = spikeList.find((p) => p > S.focusedToken);
      if (nextPos != null) target = nextPos;
      else { target = spikeList[0]; wrapped = spikeList.length > 1; }
    } else {
      const prevPos = [...spikeList].reverse().find((p) => p < S.focusedToken);
      if (prevPos != null) target = prevPos;
      else { target = spikeList[spikeList.length - 1]; wrapped = spikeList.length > 1; }
    }
    focusToken(target, true);
    if (wrapped) toast(dir > 0 ? "Wrapped to first spike" : "Wrapped to last spike");
  }

  function openRolloutAudit(i, seg) {
    S.sel = i;
    S.seg = seg;
    const row = S.index[S.run]?.rollouts[S.sel];
    S.auditStep = row && isNum(row.step) ? String(row.step) : "";
    S.focusedToken = null;
    S.scrollToToken = false;
    S.autoFocusSpike = false;
    S.autoFocusSegSpike = true;
    switchTab("audit", { resetScroll: true });
    refresh(true);
  }

  function drillToWorstToken(step, mode = "drift", sort = "max_abs_diff") {
    switchTab("audit", { resetScroll: true });
    S.auditStep = isNum(step) ? String(step) : "";
    S.auditSort = AUDIT_SORTS.some(([id]) => id === sort) ? sort : "max_abs_diff";
    S.mode = MODES.some(([id]) => id === mode) ? mode : "drift";
    S.sel = null;
    S.seg = 0;
    S.focusedToken = null;
    S.scrollToToken = false;
    S.autoFocusSpike = true;
    S.autoFocusSegSpike = false;
    refresh(true);
  }

  // Open `tab` at `step` with the filter a finding asks for. Only known values are applied.
  function drill(tab, step, filter) {
    const asked = isObj(filter) ? filter : {};
    if (isNum(step) && tab !== "audit") S.step = step;
    if (tab === "trajectories") {
      S.f = { ...noFilter(), step: isNum(step) ? String(step) : "", status: STATUSES.includes(asked.status) ? asked.status : "",
        flag: FLAGS.some(([id]) => id === asked.flag) ? asked.flag : "", breaks: asked.breaks === true };
      S.group = asked.group === true;
      S.sel = null;
    } else if (tab === "audit") {
      S.auditStep = isNum(step) ? String(step) : "";
      S.auditSort = "max_abs_diff";
      S.sel = null;
      S.seg = 0;
      S.focusedToken = null;
      S.scrollToToken = false;
      S.autoFocusSpike = true;
      S.autoFocusSegSpike = false;
      if (MODES.some(([id]) => id === asked.mode)) S.mode = asked.mode;
    }
    switchTab(tab, { resetScroll: true });
    refresh(true);
  }

  const ACTIONS = {
    tab(el) { switchTab(el.dataset.tab); refresh(true); },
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
    drillcard(el) {
      const step = Number(el.dataset.step);
      drillToWorstToken(isNum(step) ? step : null, "drift", "max_abs_diff");
    },
    ema() {
      S.ema = !S.ema;
      if (S.ema && S.emaWeight <= 0) S.emaWeight = EMA_DEFAULT;
      saveEma();
      render();
    },
    "toggle-cmpset"() {
      S.cmpExpanded = !S.cmpExpanded;
      if (!S.cmpExpanded) S.cmpQuery = "";
      render();
      $("page")?.querySelector?.('button.cmp-more[data-act="toggle-cmpset"]')?.focus?.();
    },
    pin(el) {
      const name = el.dataset.metric;
      S.pins = S.pins.includes(name) ? S.pins.filter((other) => other !== name) : [...S.pins, name].slice(-PIN_LIMIT);
      savePins();
      render();
    },
    gantt(el) { S.gantt = el.dataset.gantt; render(); },
    agantt(el) {
      if (["lifecycle", "step", "run"].includes(el.dataset.agantt)) {
        S.asyncGantt = el.dataset.agantt;
        render();
      }
    },
    "toggle-workers"() {
      S.asyncWorkersExpanded = !S.asyncWorkersExpanded;
      render();
    },
    metric(el) {
      switchTab("overview");
      S.explorer = true;
      S.metricFilter = el.dataset.metric;
      S.scrollToChart = el.dataset.metric;
      refresh(true);
    },
    open(el) {
      const i = Number(el.dataset.i);
      const group = S.snap[S.run]?.groups.find((g) => arr(g.cells).some((cell) => cell[0] === i));
      const row = S.index[S.run]?.rollouts[i] ?? (group && { step: group.step, group_id: group.group_id });
      S.sel = i;
      switchTab("trajectories", { resetScroll: true });
      S.f = { ...noFilter(), step: row ? String(row.step ?? "") : "", task: row ? String(row.group_id) : "" };
      refresh(true);
    },
    group(el) {
      switchTab("trajectories", { resetScroll: true });
      S.f = { ...noFilter(), step: el.dataset.step, task: el.dataset.task };
      S.sel = null;
      S.group = true;
      refresh(true);
    },
    select(el) { S.sel = Number(el.dataset.i); render(); },
    clear() { S.f = noFilter(); render(); },
    audit(el) { openRolloutAudit(Number(el.dataset.i), Number(el.dataset.seg)); },
    seg(el) {
      const nextSeg = Number(el.dataset.seg);
      if (nextSeg === S.seg) return;
      S.seg = nextSeg;
      S.focusedToken = null;
      S.scrollToToken = false;
      S.autoFocusSegSpike = true;
      render();
    },
    mode(el) { S.mode = el.dataset.mode; render(); },
    focustoken(el) {
      const pos = Number(el.dataset.pos ?? el.dataset.t);
      if (Number.isInteger(pos) && pos >= 0) focusToken(pos, el.dataset.src !== "token");
    },
    af(el) {
      if (!AUDIT_FILTERS.some(([id]) => id === el.dataset.af)) return;
      S.auditFilter = el.dataset.af;
      if (S.auditFilter !== "all" && S.tokenStats) {
        const matchedSpikes = spikePositions(S.tokenStats);
        if (matchedSpikes.length && (S.focusedToken == null || !matchedSpikes.includes(S.focusedToken))) {
          S.focusedToken = matchedSpikes[0];
          S.scrollToToken = true;
        }
      }
      render();
    },
    osort(el) {
      if (el.dataset.osort === "abs_diff" || el.dataset.osort === "k3") { S.outlierSort = el.dataset.osort; render(); }
    },
    spikenav(el) { stepSpike(el.dataset.dir === "prev" ? -1 : 1); },
    help() { S.helpOpen = !S.helpOpen; syncHelpModal(); },
    closehelp(el, event) {
      if (el.id === "help-modal" && event?.target?.closest?.(".help-card")) return;
      S.helpOpen = false;
      syncHelpModal();
    },
    zoom(el) {
      const zkind = el.dataset.zkind, zkey = el.dataset.zkey;
      if (zkind === "panel" || zkind === "chart" || zkind === "gantt") openZoom(zkind, zkey ?? "", el);
    },
    zseries(el) {
      if (!S.zoom) return;
      const key = el.dataset.zseries;
      if (key == null) return;
      if (S.zoom.hidden.has(key)) S.zoom.hidden.delete(key);
      else S.zoom.hidden.add(key);
      syncZoomModal(false);
    },
    gzoom(el) {
      if (!S.zoom || S.zoom.kind !== "gantt") return;
      const mul = Number(el.dataset.gzoom);
      if (mul === 1 || mul === 2 || mul === 4) {
        S.zoom.ganttZoom = mul;
        syncZoomModal(false);
      }
    },
    closezoom(el, event) {
      if (el.id === "zoom-modal" && event?.target?.closest?.(".zoom-card")) return;
      closeZoom(true);
    },
    async csv() { download(txt`${fileName(S.run)}.metrics.csv`, await api("csv", { run: S.run }), "text/csv"); },
    async perfetto() {
      const trace = BUNDLE
        ? (S.trace[S.run]?.trace ?? await api("trace", { run: S.run }))
        : await api("trace", { run: S.run, download: "1" });
      download(txt`${fileName(S.run)}.trace.json`, JSON.stringify(trace), "application/json");
    },
  };

  function toggleFolds(suffix) {
    const folds = [...$("page").querySelectorAll("details.fold")].filter((d) => String(d.dataset.k || "").endsWith(suffix));
    if (!folds.length) return false;
    const shouldOpen = folds.some((d) => !d.open);
    for (const d of folds) {
      d.open = shouldOpen;
      if (d.dataset.k) S.details[detailKey(d.dataset.k)] = shouldOpen;
    }
    return true;
  }

  function trapZoomTab(event) {
    if (!zoomModalEl) return;
    const focusables = Array.from(zoomModalEl.querySelectorAll?.(
      "button, a[href], input, select, textarea, [tabindex]"
    ) || []).filter((el) => !el.disabled && !el.hidden && el.getAttribute?.("tabindex") !== "-1");
    if (!focusables.length) return;
    const curIdx = focusables.indexOf(document.activeElement);
    const nextIdx = event.shiftKey
      ? (curIdx <= 0 ? focusables.length - 1 : curIdx - 1)
      : (curIdx < 0 || curIdx >= focusables.length - 1 ? 0 : curIdx + 1);
    focusables[nextIdx].focus?.();
    event.preventDefault();
  }

  function handleKeydown(event) {
    if (event.defaultPrevented || event.isComposing || event.keyCode === 229) return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const target = event.target;
    const tag = String(target?.tagName || "").toUpperCase();
    const inputType = String(target?.type || "").toLowerCase();
    if (tag === "INPUT" && inputType === "range") {
      if (event.key === "Escape") {
        if (S.zoom) closeZoom(true);
        else target.blur?.();
        event.preventDefault();
      } else if (event.key === "Tab" && S.zoom) {
        trapZoomTab(event);
      }
      return;
    }
    const isTextControl = tag === "TEXTAREA" || tag === "SELECT" || Boolean(target?.isContentEditable)
      || (tag === "INPUT" && !["checkbox", "radio", "button", "submit", "reset"].includes(inputType));
    if (isTextControl) {
      if (event.key === "Escape") { target.blur?.(); event.preventDefault(); }
      return;
    }
    const isInteractive = tag === "BUTTON" || tag === "SUMMARY" || tag === "A"
      || (tag === "INPUT" && ["checkbox", "radio", "button", "submit", "reset"].includes(inputType));
    if (isInteractive && (event.key === "Enter" || event.key === " ")) return;
    if (!isInteractive && target?.dataset?.act && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      Promise.resolve(ACTIONS[target.dataset.act]?.(target, event)).catch((error) => { S.error = String(error.message || error); chrome(); });
      return;
    }
    if (S.helpOpen) {
      if (event.key === "Escape") { S.helpOpen = false; syncHelpModal(); event.preventDefault(); }
      return;
    }
    if (S.zoom) {
      if (event.key === "Escape") { closeZoom(true); event.preventDefault(); return; }
      if (event.key === "?") { S.helpOpen = true; syncHelpModal(); event.preventDefault(); return; }
      if (event.key === "Tab") { trapZoomTab(event); return; }
      return;
    }
    const cmpMenu = $("compare");
    if (cmpMenu?.open) {
      if (event.key === "Escape") { cmpMenu.open = false; event.preventDefault(); }
      return;
    }
    const key = event.key;
    const isRepeatNav = ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "j", "k"].includes(key);
    if (event.repeat) {
      if (!isRepeatNav) return;
      if (S.keyRaf) { event.preventDefault(); return; }
      S.keyRaf = true;
      const release = () => { S.keyRaf = false; };
      if (typeof requestAnimationFrame === "function") requestAnimationFrame(release);
      else release();
    }

    // Global shortcuts
    if (key === "?") { S.helpOpen = !S.helpOpen; syncHelpModal(); event.preventDefault(); return; }
    if (key === "1" || key === "2" || key === "3" || key === "4") {
      const nextTab = TABS[Number(key) - 1]?.[0];
      if (nextTab) { switchTab(nextTab); refresh(true); event.preventDefault(); return; }
    }
    if (key === "r" && !event.shiftKey) { refresh(true); toast("Refreshing\u2026"); event.preventDefault(); return; }

    // Tab-specific shortcuts
    if (S.tab === "trajectories") {
      const idxData = S.index[S.run];
      if (key === "ArrowDown" || key === "j" || key === "ArrowUp" || key === "k") {
        if (!idxData) return;
        const st = trajSnapshot(idxData);
        if (!st || !st.shown.length) return;
        const delta = (key === "ArrowDown" || key === "j" ? 1 : -1) * (event.shiftKey ? 10 : 1);
        const cur = st.shown.findIndex((r) => r.i === S.sel);
        const nextIdx = Math.max(0, Math.min(st.shown.length - 1, (cur < 0 ? 0 : cur) + delta));
        event.preventDefault();
        if (st.shown[nextIdx].i !== S.sel) { S.sel = st.shown[nextIdx].i; render(); }
        return;
      }
      if (key === "ArrowLeft" || key === "ArrowRight") {
        const all = arr(idxData?.rollouts);
        const steps = [...new Set(all.map((r) => intStepOf(r.step)).filter((s) => s != null))].sort((a, b) => a - b);
        if (!steps.length) return;
        const curRow = S.sel != null ? all.find((r) => r.i === S.sel) : null;
        let nextStep;
        if (S.f.step === "") {
          nextStep = curRow && intStepOf(curRow.step) != null ? intStepOf(curRow.step)
            : (key === "ArrowRight" ? steps[0] : steps[steps.length - 1]);
        } else {
          const curIdx = steps.indexOf(Number(S.f.step));
          const stepDir = key === "ArrowRight" ? 1 : -1;
          nextStep = steps[Math.max(0, Math.min(steps.length - 1, (curIdx < 0 ? 0 : curIdx) + stepDir))];
        }
        S.f.step = String(nextStep);
        S.sel = null;
        render();
        const cnt = all.filter((r) => intStepOf(r.step) === nextStep).length;
        toast(txt`Step ${nextStep} \u00b7 ${cnt} rollouts`);
        event.preventDefault();
        return;
      }
      if (key === "a") {
        const curRow = S.sel != null ? arr(idxData?.rollouts).find((r) => r.i === S.sel) : null;
        if (curRow && arr(curRow.audit).length) openRolloutAudit(curRow.i, curRow.audit[0]);
        else if (curRow && !BUNDLE && runHasAudit()) openRolloutAudit(curRow.i, 0);
        else toast("No token audit for this rollout");
        event.preventDefault();
        return;
      }
      if (key === "t") { if (toggleFolds(":think")) event.preventDefault(); return; }
      if (key === "p") { if (toggleFolds(":prompt")) event.preventDefault(); return; }
      if (key === "/") {
        const box = document.querySelector('input[data-f="task"]');
        if (box) { box.focus?.(); event.preventDefault(); }
        return;
      }
    } else if (S.tab === "audit") {
      if (key === "ArrowDown" || key === "j" || key === "ArrowUp" || key === "k") {
        const rolloutSel = $("audit-rollout");
        const opts = rolloutSel ? Array.from(rolloutSel.children || []) : [];
        if (!opts.length) return;
        const cur = opts.findIndex((o) => o.value === String(S.sel));
        const delta = key === "ArrowDown" || key === "j" ? 1 : -1;
        const nextIdx = Math.max(0, Math.min(opts.length - 1, (cur < 0 ? 0 : cur) + delta));
        event.preventDefault();
        const nextVal = Number(opts[nextIdx].value);
        if (Number.isInteger(nextVal) && nextVal !== S.sel) {
          S.sel = nextVal;
          const picked = arr(S.auditIndex[S.run]?.rollouts).find((r) => r.i === S.sel) || own(S.auditLight, txt`${S.run}:${S.sel}`);
          applySpikeTarget(picked, true);
          S.autoFocusSpike = false;
          render();
        }
        return;
      }
      if (key === "ArrowLeft" || key === "ArrowRight") {
        stepSpike(key === "ArrowLeft" ? -1 : 1);
        event.preventDefault();
        return;
      }
      if (key === "[" || key === "]") {
        const light = arr(S.auditIndex[S.run]?.rollouts).find((r) => r.i === S.sel) || own(S.auditLight, txt`${S.run}:${S.sel}`);
        const segs = [...new Set(arr(light?.audit).filter(isNum))].sort((a, b) => a - b);
        if (segs.length <= 1) { toast("Only one segment"); event.preventDefault(); return; }
        const idx = segs.indexOf(S.seg);
        const nextSeg = segs[((idx < 0 ? 0 : idx) + (key === "]" ? 1 : -1) + segs.length) % segs.length];
        S.seg = nextSeg; S.focusedToken = null; S.scrollToToken = false; S.autoFocusSegSpike = true;
        render();
        event.preventDefault();
        return;
      }
      if (key === "m" || key === "M") {
        const cur = MODES.findIndex(([id]) => id === S.mode);
        const dir = key === "M" ? -1 : 1;
        S.mode = MODES[((cur < 0 ? 0 : cur) + dir + MODES.length) % MODES.length][0];
        render();
        event.preventDefault();
        return;
      }
      if (key === "f") {
        const cur = AUDIT_FILTERS.findIndex(([id]) => id === S.auditFilter);
        const nextAf = AUDIT_FILTERS[((cur < 0 ? 0 : cur) + 1) % AUDIT_FILTERS.length][0];
        ACTIONS.af({ dataset: { af: nextAf } });
        event.preventDefault();
        return;
      }
      if (key === "s") {
        S.outlierSort = S.outlierSort === "abs_diff" ? "k3" : "abs_diff";
        render();
        event.preventDefault();
        return;
      }
      if (key === "t" && S.sel != null) {
        ACTIONS.open({ dataset: { i: String(S.sel) } });
        event.preventDefault();
        return;
      }
      if (key === "Escape" && S.focusedToken != null) {
        focusToken(null, false);
        event.preventDefault();
        return;
      }
    } else if (S.tab === "timeline") {
      if (key === "ArrowLeft" || key === "ArrowRight") {
        const snap = S.snap[S.run];
        const steps = arr(snap?.steps).map((s) => s.step).filter(isNum);
        if (!steps.length) return;
        const active = focusStep(snap);
        const cur = steps.indexOf(active);
        const nextIdx = Math.max(0, Math.min(steps.length - 1, (cur < 0 ? steps.length - 1 : cur) + (key === "ArrowRight" ? 1 : -1)));
        S.step = steps[nextIdx];
        render();
        event.preventDefault();
        return;
      }
      if (key === "l") { S.step = null; render(); event.preventDefault(); return; }
    } else if (S.tab === "overview") {
      if (key === "/") {
        S.explorer = true;
        render();
        $("metric-filter")?.focus?.();
        event.preventDefault();
        return;
      }
      if (key === "e") { ACTIONS.ema(); event.preventDefault(); return; }
    }
  }

  function listen() {
    document.addEventListener("click", (event) => {
      hideTip();
      const el = event.target.closest("[data-act]");
      if (el && el.id !== "zoom-modal") {
        if (el.disabled) return;
        if (el.tagName === "A") event.preventDefault();
        Promise.resolve(ACTIONS[el.dataset.act]?.(el, event)).catch((error) => { S.error = String(error.message || error); chrome(); });
        return;
      }
      const drillSvg = event.target.closest?.('svg[data-drill="audit"]');
      if (drillSvg) {
        const clickedStep = drillSvg.dataset.panel != null ? stepUnder(drillSvg, event) : chartStepUnder(drillSvg, event);
        const sortPref = String(drillSvg.dataset.chart || "").includes("k3_kl") ? "k3_kl" : "max_abs_diff";
        if (isNum(clickedStep)) drillToWorstToken(clickedStep, "drift", sortPref);
        return;
      }
      if (el && el.id === "zoom-modal") {
        ACTIONS.closezoom(el, event);
        return;
      }
      const zoomSvg = event.target.closest?.('svg[data-zoomable="1"]');
      if (zoomSvg) {
        if (zoomSvg.dataset.panel != null) openZoom("panel", zoomSvg.dataset.panel, zoomSvg);
        else if (zoomSvg.dataset.chart != null) openZoom("chart", zoomSvg.dataset.chart, zoomSvg);
      }
    });
    document.addEventListener("change", (event) => {
      const el = event.target;
      if (el.id === "run") selectRun(el.value);
      else if (el.dataset.cmp) {
        S.cmp = el.checked ? [...S.cmp, el.dataset.cmp].slice(0, SLOTS - 1) : S.cmp.filter((id) => id !== el.dataset.cmp);
        if (!el.checked) delete S.colors[el.dataset.cmp];
        refresh(true);
      } else if (el.id === "audit-step") {
        S.auditStep = el.value;
        S.sel = null; S.seg = 0; S.focusedToken = null; S.scrollToToken = false; S.autoFocusSpike = true;
        refresh(true);
      } else if (el.id === "audit-sort") {
        S.auditSort = el.value;
        S.autoFocusSpike = true;
        refresh(true);
      } else if (el.id === "audit-rollout") {
        S.sel = Number(el.value);
        const picked = arr(S.auditIndex[S.run]?.rollouts).find((r) => r.i === S.sel) || own(S.auditLight, txt`${S.run}:${S.sel}`);
        applySpikeTarget(picked, true);
        S.autoFocusSpike = false;
        render();
      } else if (el.dataset.f === "group") { S.group = el.checked; render(); }
      else if (el.dataset.f === "breaks") { S.f.breaks = el.checked; render(); }
      else if (el.dataset.f && el.tagName === "SELECT") {
        S.f[el.dataset.f] = el.value;
        if (el.dataset.f === "flag" && el.value === "audited" && !BUNDLE && !S.index[S.run]?.withAudit) refresh(true);
        else render();
      }
    });
    document.addEventListener("input", (event) => {
      const el = event.target;
      if (el?.dataset?.role === "ema-smooth") {
        const nextW = clampEma(el.value);
        S.emaWeight = nextW;
        if (!S.ema && nextW > 0) S.ema = true;
        saveEma();
        patchEmaControls(el);
        patchOverviewChartsOnly(S.snap[S.run]);
        writeUrl();
        return;
      }
      const typed = el.id === "metric-filter" || el.id === "cmp-filter" || (el.dataset.f && el.type === "text");
      if (!typed) return;
      if (el.id === "metric-filter") S.metricFilter = el.value;
      else if (el.id === "cmp-filter") S.cmpQuery = el.value;
      else S.f[el.dataset.f] = el.value;
      const at = el.selectionStart, id = el.id, f = el.dataset.f;
      render();
      const again = id ? $(id) : document.querySelector(txt`input[data-f="${f}"]`);
      if (again) { again.focus(); again.setSelectionRange(at, at); }
    });
    const startEmaDrag = (event) => {
      if (event.target?.dataset?.role === "ema-smooth") S.emaDragging = true;
    };
    const endEmaDrag = () => { S.emaDragging = false; };
    document.addEventListener("pointerdown", startEmaDrag);
    document.addEventListener("mousedown", startEmaDrag);
    document.addEventListener("pointerup", endEmaDrag);
    document.addEventListener("pointercancel", endEmaDrag);
    document.addEventListener("keydown", handleKeydown);
    document.addEventListener("scroll", hideTip, true);
    const tip = $("tip");
    document.addEventListener("mousemove", (event) => {
      const el = event.target.closest?.("[data-t], [data-tip], svg[data-chart], svg[data-panel]");
      const inZoom = Boolean(el && isZoomSvg(el));
      const step = el?.dataset.panel != null && !el.dataset.tip ? stepUnder(el, event) : null;  // one step, every panel
      let html = null;
      if (el?.dataset.t != null) html = tokenTip(Number(el.dataset.t));
      else if (el?.dataset.tip) html = esc(el.dataset.tip);
      else if (el?.dataset.panel != null) html = panelTip(el, step);
      else if (el) html = chartHover(el, event);
      if (S.zoom && !inZoom) {
        S.zoom.hoverStep = null;
        for (const group of zoomModalEl?.querySelectorAll?.("svg .hover") || []) group.innerHTML = "";
      }
      for (const group of document.querySelectorAll("svg[data-chart] .hover")) {
        if (group.parentNode !== el) group.innerHTML = "";
      }
      if (inZoom) {
        if (step != null) crosshair(el, step);
      } else {
        if (step != null) crosshair(el, step);
        for (const panel of document.querySelectorAll("svg[data-panel]")) {
          if (panel !== el && !isZoomSvg(panel)) crosshair(panel, step);
        }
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
      if (S.zoom) {
        S.zoom.hoverStep = null;
        for (const group of zoomModalEl?.querySelectorAll?.("svg .hover") || []) group.innerHTML = "";
      }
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
      S.emaDragging = false;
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
    window.addEventListener("hashchange", () => {
      const prevTab = S.tab, prevRun = S.run;
      readUrl();
      if (S.tab !== prevTab || S.run !== prevRun) closeZoom(false);
      refresh(true);
    });
    window.addEventListener("resize", () => { if (S.tab === "audit") syncAuditLayout($("page")); });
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
    loadEma();
    readUrl(true);
    listen();
    refresh(true);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
