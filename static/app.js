/* BanditFeed frontend. It uses the FastAPI backend when available, and falls
   back to a browser-side static demo on hosts like Netlify. */

const ALG_LABELS = {
  linucb: "LinUCB",
  thompson: "Thompson Sampling",
  neural_linucb: "Neural-LinUCB",
  epsilon_greedy: "ε-greedy",
  random: "Random",
};

const ALG_COLORS = {
  linucb: "#58a6ff",
  thompson: "#bc8cff",
  neural_linucb: "#3fb950",
  epsilon_greedy: "#ffa657",
  random: "#f85149",
};

const TOPIC_ART = {
  tech: ["#172554", "#38bdf8", "#0f172a"],
  science: ["#064e3b", "#34d399", "#052e2b"],
  business: ["#312e81", "#a78bfa", "#111827"],
  sports: ["#14532d", "#facc15", "#0f172a"],
  entertainment: ["#4c0519", "#fb7185", "#1f1117"],
  politics: ["#1e3a8a", "#f97316", "#111827"],
  lifestyle: ["#164e63", "#2dd4bf", "#082f49"],
  education: ["#581c87", "#c084fc", "#14081f"],
};

const state = {
  sessionId: null,
  algorithm: "linucb",
  topics: [],
  featureLabels: [],
  weightsChart: null,
  rewardChart: null,
  regretChart: null,
  regretLoaded: false,
  lastPick: null,
  batchSize: 6,
  staticMode: false,
};

const STATIC_ALGORITHMS = [
  "linucb",
  "thompson",
  "neural_linucb",
  "epsilon_greedy",
  "random",
];

function dot(a, b) {
  let out = 0;
  for (let i = 0; i < a.length; i += 1) out += Number(a[i]) * Number(b[i]);
  return out;
}

function identity(n, scale = 1) {
  return Array.from({ length: n }, (_, r) =>
    Array.from({ length: n }, (_, c) => (r === c ? scale : 0)),
  );
}

function matVec(m, v) {
  return m.map((row) => dot(row, v));
}

function diagStd(m) {
  return m.map((row, i) => Math.sqrt(Math.max(0, Number(row[i] || 0))));
}

function seededRandom(seed) {
  let x = seed >>> 0;
  return () => {
    x = (1664525 * x + 1013904223) >>> 0;
    return x / 2 ** 32;
  };
}

function shuffledIndexes(n, seed = Date.now()) {
  const rng = seededRandom(seed);
  const arr = Array.from({ length: n }, (_, i) => i);
  for (let i = arr.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function createClientModel(algorithm, d) {
  if (algorithm === "random") {
    return { algorithm, d, n_updates: 0, rng: seededRandom(Date.now()) };
  }
  if (algorithm === "thompson") {
    return {
      algorithm,
      d,
      Sigma: identity(d),
      scaledB: Array(d).fill(0),
      mu: Array(d).fill(0),
      noiseVar: 0.25 ** 2,
      n_updates: 0,
    };
  }
  return {
    algorithm,
    d,
    A_inv: identity(d),
    b: Array(d).fill(0),
    theta: Array(d).fill(0),
    alpha: algorithm === "epsilon_greedy" ? 0 : 1,
    n_updates: 0,
  };
}

function explainClientModel(model, contexts) {
  if (model.algorithm === "random") {
    return contexts.map(() => ({ score: model.rng(), note: "random" }));
  }
  if (model.algorithm === "thompson") {
    return contexts.map((x) => {
      const mean = dot(x, model.mu);
      const sx = matVec(model.Sigma, x);
      const std = Math.sqrt(Math.max(0, dot(sx, x)));
      return { mean, std, score: mean + std };
    });
  }
  return contexts.map((x) => {
    const exploit = dot(x, model.theta);
    if (model.algorithm === "epsilon_greedy") {
      return { score: exploit, epsilon: 0.1 };
    }
    const ax = matVec(model.A_inv, x);
    const explore = model.alpha * Math.sqrt(Math.max(0, dot(ax, x)));
    return { exploit, explore, score: exploit + explore };
  });
}

function updateClientModel(model, x, reward) {
  if (model.algorithm === "random") {
    model.n_updates += 1;
    return;
  }
  if (model.algorithm === "thompson") {
    const sx = matVec(model.Sigma, x);
    const denom = model.noiseVar + dot(x, sx);
    for (let r = 0; r < model.d; r += 1) {
      for (let c = 0; c < model.d; c += 1) {
        model.Sigma[r][c] -= (sx[r] * sx[c]) / denom;
      }
      model.scaledB[r] += (Number(reward) / model.noiseVar) * Number(x[r]);
    }
    model.mu = matVec(model.Sigma, model.scaledB);
    model.n_updates += 1;
    return;
  }

  const ax = matVec(model.A_inv, x);
  const denom = 1 + dot(x, ax);
  for (let r = 0; r < model.d; r += 1) {
    for (let c = 0; c < model.d; c += 1) {
      model.A_inv[r][c] -= (ax[r] * ax[c]) / denom;
    }
    model.b[r] += Number(reward) * Number(x[r]);
  }
  model.theta = matVec(model.A_inv, model.b);
  model.n_updates += 1;
}

function clientBeliefs(model) {
  if (model.algorithm === "random") {
    return { name: "random", n_updates: model.n_updates };
  }
  if (model.algorithm === "thompson") {
    return {
      name: "thompson",
      theta: model.mu,
      theta_std: diagStd(model.Sigma),
      n_updates: model.n_updates,
    };
  }
  return {
    name: model.algorithm,
    theta: model.theta,
    theta_std: diagStd(model.A_inv),
    n_updates: model.n_updates,
    alpha: model.alpha,
  };
}

function breakdownScore(row) {
  return Number(row.score ?? row.mean ?? 0);
}

function staticMatchScore(score, allScores, rank, k, hasFeedback) {
  if (!hasFeedback) return Math.round(58 + 10 * (1 - rank / Math.max(1, k - 1)));
  const low = Math.min(...allScores);
  const high = Math.max(...allScores);
  const scaled = high <= low + 1e-9
    ? 1 - rank / Math.max(1, k - 1)
    : (Number(score) - low) / (high - low);
  return Math.round(55 + 44 * Math.max(0, Math.min(1, scaled)));
}

function staticDecisionLabel(row, hasFeedback) {
  if (!hasFeedback) return "Taste probe";
  if ("exploit" in row && "explore" in row) {
    return Number(row.explore) > Math.abs(Number(row.exploit)) * 1.25
      ? "Exploring"
      : "Recommended";
  }
  if ("mean" in row && "std" in row) {
    return Number(row.std) > Math.max(0.12, Math.abs(Number(row.mean)) * 1.25)
      ? "Exploring"
      : "Recommended";
  }
  if (row.note === "random") return "Random baseline";
  return "Recommended";
}

function staticRankingReason(item, row, hasFeedback) {
  const topic = item.dominant_topic || "this topic";
  const length = item.length_bucket || "this length";
  if (!hasFeedback) return `Learning whether you like ${topic} and ${length} articles.`;
  if ("exploit" in row && "explore" in row) {
    return staticDecisionLabel(row, hasFeedback) === "Exploring"
      ? `Testing uncertain ground around ${topic} articles.`
      : `Ranked high from learned ${topic} and ${length} signals.`;
  }
  if ("mean" in row && "std" in row) {
    return staticDecisionLabel(row, hasFeedback) === "Exploring"
      ? `Sampling ${topic} because uncertainty is still useful.`
      : `Posterior mean favors this ${topic} article.`;
  }
  if (row.note === "random") return "Shown by the random baseline for comparison.";
  return `Ranked high by the current ${topic} score.`;
}

const staticBackend = {
  itemsData: null,
  sessions: new Map(),
  cursor: 0,
  order: [],

  async ensureItems() {
    if (this.itemsData) return this.itemsData;
    const res = await fetch("/data/generated/items.json");
    if (!res.ok) throw new Error("Static article catalog not found.");
    this.itemsData = await res.json();
    this.order = shuffledIndexes(this.itemsData.items.length);
    return this.itemsData;
  },

  async request(path, opts = {}) {
    const data = await this.ensureItems();
    const url = new URL(path, window.location.origin);
    const pathname = url.pathname;

    if (pathname === "/api/items_meta") {
      return {
        topics: data.topics,
        length_buckets: data.length_buckets,
        feature_dim: data.feature_dim,
        n_items: data.items.length,
      };
    }

    if (pathname === "/api/algorithms") {
      return { algorithms: STATIC_ALGORITHMS, default: "linucb" };
    }

    if (pathname === "/api/session") {
      const body = opts.body ? JSON.parse(opts.body) : {};
      const algorithm = STATIC_ALGORITHMS.includes(body.algorithm)
        ? body.algorithm
        : "linucb";
      if (this.cursor >= data.items.length) {
        this.order = shuffledIndexes(data.items.length);
        this.cursor = 0;
      }
      const step = Math.max(1, Math.min(state.batchSize, data.items.length));
      const offset = this.cursor;
      this.cursor += step;
      const sid = `static-${Date.now()}-${Math.random().toString(16).slice(2)}`;
      this.sessions.set(sid, {
        algorithm,
        model: createClientModel(algorithm, Number(data.feature_dim || 10)),
        displayed: new Set(),
        freshOrder: this.order.slice(offset).concat(this.order.slice(0, offset)),
        rewards: [],
        itemIds: [],
        createdAt: Math.floor(Date.now() / 1000),
      });
      return { session_id: sid, algorithm, created_at: Math.floor(Date.now() / 1000) };
    }

    if (pathname.startsWith("/api/feed/")) {
      const sid = decodeURIComponent(pathname.replace("/api/feed/", ""));
      const session = this.sessions.get(sid);
      if (!session) throw new Error("session not found");
      const k = Number(url.searchParams.get("k") || state.batchSize);
      const candidateIdx = data.items
        .map((_, i) => i)
        .filter((i) => !session.displayed.has(i));
      const contexts = candidateIdx.map((i) => data.items[i].feature_vector.map(Number));
      const breakdown = explainClientModel(session.model, contexts);
      const scores = breakdown.map(breakdownScore);
      const isFresh = session.rewards.length === 0 && session.displayed.size === 0;
      let localOrder;
      if (isFresh) {
        const topItems = session.freshOrder.filter((i) => candidateIdx.includes(i)).slice(0, k);
        localOrder = topItems.map((i) => candidateIdx.indexOf(i));
      } else if (session.algorithm === "epsilon_greedy" && Math.random() < 0.1) {
        localOrder = shuffledIndexes(candidateIdx.length).slice(0, k);
      } else {
        localOrder = breakdown
          .map((row, i) => ({ i, score: breakdownScore(row) }))
          .sort((a, b) => b.score - a.score)
          .slice(0, k)
          .map((row) => row.i);
      }

      return {
        items: localOrder.map((localI, rank) => {
          const itemIdx = candidateIdx[localI];
          session.displayed.add(itemIdx);
          const row = breakdown[localI];
          const item = { ...data.items[itemIdx] };
          item.rank = rank;
          item.article_url = item.url || `/article/${item.id}`;
          item.score_breakdown = row;
          item.match_score = staticMatchScore(
            scores[localI],
            scores,
            rank,
            localOrder.length,
            !isFresh,
          );
          item.decision_label = staticDecisionLabel(row, !isFresh);
          item.rank_label = isFresh
            ? `Taste probe #${rank + 1}`
            : `Predicted #${rank + 1} for you`;
          item.ranking_reason = staticRankingReason(item, row, !isFresh);
          return item;
        }),
      };
    }

    if (pathname === "/api/event") {
      const body = opts.body ? JSON.parse(opts.body) : {};
      const session = this.sessions.get(body.session_id);
      if (!session) throw new Error("session not found");
      const item = data.items[Number(body.item_id)];
      updateClientModel(session.model, item.feature_vector.map(Number), Number(body.reward));
      session.rewards.push(Number(body.reward));
      session.itemIds.push(Number(body.item_id));
      return { n_updates: session.rewards.length };
    }

    if (pathname.startsWith("/api/stats/")) {
      const sid = decodeURIComponent(pathname.replace("/api/stats/", ""));
      const session = this.sessions.get(sid);
      if (!session) throw new Error("session not found");
      const clicks = session.rewards.reduce((sum, reward) => sum + Number(reward), 0);
      return {
        algorithm: session.algorithm,
        n_impressions: session.rewards.length,
        n_clicks: clicks,
        ctr: session.rewards.length ? clicks / session.rewards.length : 0,
        rewards: session.rewards,
        item_ids: session.itemIds,
        beliefs: clientBeliefs(session.model),
      };
    }

    if (pathname === "/api/regret") {
      const res = await fetch("/data/generated/regret.json");
      if (!res.ok) throw new Error("Static regret data not found.");
      return res.json();
    }

    throw new Error(`Unsupported static endpoint: ${pathname}`);
  },
};

async function api(path, opts = {}) {
  if (state.staticMode && path.startsWith("/api/")) {
    return staticBackend.request(path, opts);
  }
  try {
    const res = await fetch(path, opts);
    if (!res.ok) {
      const detail = await res.text();
      if (path.startsWith("/api/")) {
        state.staticMode = true;
        return staticBackend.request(path, opts);
      }
      throw new Error(`${res.status} ${path}: ${detail}`);
    }
    return res.json();
  } catch (err) {
    if (path.startsWith("/api/")) {
      state.staticMode = true;
      return staticBackend.request(path, opts);
    }
    throw err;
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function articleImageSrc(item) {
  const palette = TOPIC_ART[item.dominant_topic] || TOPIC_ART.tech;
  const seed = Number(item.id || 0);
  const x1 = 18 + ((seed * 7) % 48);
  const x2 = 160 + ((seed * 11) % 80);
  const y1 = 34 + ((seed * 5) % 38);
  const y2 = 116 + ((seed * 13) % 42);
  const svg = `
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 180">
      <defs>
        <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="${palette[0]}"/>
          <stop offset="1" stop-color="${palette[2]}"/>
        </linearGradient>
        <filter id="soft"><feGaussianBlur stdDeviation="18"/></filter>
      </defs>
      <rect width="320" height="180" fill="url(#bg)"/>
      <circle cx="${x1}" cy="${y1}" r="58" fill="${palette[1]}" opacity="0.34" filter="url(#soft)"/>
      <circle cx="${x2}" cy="${y2}" r="74" fill="${palette[1]}" opacity="0.18" filter="url(#soft)"/>
      <path d="M-20 145 C 55 90, 108 190, 178 118 S 280 71, 348 111" fill="none" stroke="${palette[1]}" stroke-width="12" opacity="0.36"/>
      <path d="M0 32 H320 M0 64 H320 M0 96 H320 M0 128 H320" stroke="#ffffff" stroke-width="1" opacity="0.07"/>
    </svg>`;
  return `data:image/svg+xml;charset=UTF-8,${encodeURIComponent(svg)}`;
}

function formatScore(breakdown) {
  if (!breakdown) return "—";
  if ("exploit" in breakdown && "explore" in breakdown) {
    return `${breakdown.exploit.toFixed(2)} + ${breakdown.explore.toFixed(2)}`;
  }
  if ("mean" in breakdown && "std" in breakdown) {
    return `${breakdown.mean.toFixed(2)} ± ${breakdown.std.toFixed(2)}`;
  }
  if ("score" in breakdown) return breakdown.score.toFixed(2);
  return "—";
}

function matchScore(item) {
  const raw = Number(item.match_score ?? 50);
  return Math.max(0, Math.min(99, Math.round(raw)));
}

function decisionClass(label) {
  return String(label || "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "") || "recommended";
}

async function init() {
  const meta = await api("/api/items_meta");
  state.topics = meta.topics;
  state.featureLabels = state.topics.concat(["length", "recency"]);

  const algs = await api("/api/algorithms");
  const select = document.getElementById("algorithm-select");
  algs.algorithms.forEach((a) => {
    const opt = document.createElement("option");
    opt.value = a;
    opt.textContent = ALG_LABELS[a] || a;
    if (a === algs.default) opt.selected = true;
    select.appendChild(opt);
  });
  state.algorithm = select.value;
  select.addEventListener("change", () => {
    state.algorithm = select.value;
    startSession();
  });
  document.getElementById("restart-btn").addEventListener("click", startSession);
  initWhyDialog();

  initTabs();
  initCharts();
  await startSession();
}

function initWhyDialog() {
  const dialog = document.getElementById("why-dialog");
  const button = document.getElementById("why-btn");
  if (!dialog || !button) return;
  button.addEventListener("click", () => {
    if (typeof dialog.showModal === "function") {
      dialog.showModal();
    } else {
      dialog.setAttribute("open", "");
    }
  });
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) {
      dialog.close();
    }
  });
}

function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
}

function activateTab(name) {
  document.querySelectorAll(".tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === name);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `${name}-tab`);
  });
  if (name === "regret" && !state.regretLoaded) {
    loadRegret();
  }
}

async function loadRegret() {
  const status = document.getElementById("regret-status");
  status.className = "regret-status";
  status.textContent = "Loading…";
  try {
    const data = await api("/api/regret");
    state.regretLoaded = true;
    renderRegret(data);
    status.textContent =
      `${data.n_users} simulated users · ${data.n_steps} steps · ${data.candidate_k}-arm action sets`;
  } catch (err) {
    status.className = "regret-status error";
    status.textContent =
      "No regret data yet. Run `python scripts/simulate_regret.py` to populate this chart.";
  }
}

function createChart(canvasId, config) {
  const canvas = document.getElementById(canvasId);
  if (window.Chart && canvas) {
    return new Chart(canvas.getContext("2d"), config);
  }
  return {
    data: config.data,
    update() {},
    destroy() {},
  };
}

function renderRegret(data) {
  const tickColor = "#8b949e";
  const gridColor = "rgba(255,255,255,0.05)";
  const labels = Array.from({ length: data.n_steps }, (_, i) => i + 1);
  const datasets = data.algorithms.map((alg) => ({
    label: ALG_LABELS[alg] || alg,
    data: data.cumulative_regret[alg],
    borderColor: ALG_COLORS[alg] || "#888",
    backgroundColor: "transparent",
    borderWidth: 2,
    pointRadius: 0,
    tension: 0.15,
  }));
  if (state.regretChart) state.regretChart.destroy();
  state.regretChart = createChart(
    "regret-chart",
    {
      type: "line",
      data: { labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 250 },
        interaction: { mode: "index", intersect: false },
        scales: {
          x: {
            grid: { color: gridColor },
            ticks: { color: tickColor, maxTicksLimit: 10 },
            title: { display: true, text: "Step", color: tickColor },
          },
          y: {
            beginAtZero: true,
            grid: { color: gridColor },
            ticks: { color: tickColor },
            title: { display: true, text: "Cumulative regret", color: tickColor },
          },
        },
        plugins: {
          legend: { labels: { color: "#c9d1d9", boxWidth: 14 } },
        },
      },
    },
  );
}

function initCharts() {
  const tickColor = "#8b949e";
  const gridColor = "rgba(255,255,255,0.05)";

  state.weightsChart = createChart(
    "weights-chart",
    {
      type: "bar",
      data: {
        labels: state.featureLabels,
        datasets: [
          {
            label: "Posterior mean",
            data: state.featureLabels.map(() => 0),
            backgroundColor: "rgba(88, 166, 255, 0.55)",
            borderColor: "rgba(88, 166, 255, 1)",
            borderWidth: 1,
            stds: [],
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 250 },
        scales: {
          x: { grid: { color: gridColor }, ticks: { color: tickColor } },
          y: { grid: { color: gridColor }, ticks: { color: tickColor } },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              afterLabel: (ctx) => {
                const stds = ctx.dataset.stds || [];
                const s = stds[ctx.dataIndex];
                return s === undefined ? "" : `± ${Number(s).toFixed(3)}`;
              },
            },
          },
        },
      },
    },
  );

  state.rewardChart = createChart(
    "reward-chart",
    {
      type: "line",
      data: {
        labels: [],
        datasets: [
          {
            label: "Cumulative clicks",
            data: [],
            borderColor: "#3fb950",
            backgroundColor: "rgba(63, 185, 80, 0.18)",
            fill: true,
            tension: 0.25,
            pointRadius: 0,
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 250 },
        scales: {
          x: {
            grid: { color: gridColor },
            ticks: { color: tickColor },
            title: { display: true, text: "Impressions", color: tickColor },
          },
          y: {
            beginAtZero: true,
            grid: { color: gridColor },
            ticks: { color: tickColor, stepSize: 1 },
          },
        },
        plugins: { legend: { display: false } },
      },
    },
  );
}

async function startSession() {
  const refreshButton = document.getElementById("restart-btn");
  refreshButton.disabled = true;
  refreshButton.textContent = "Refreshing...";
  try {
    const s = await api("/api/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ algorithm: state.algorithm }),
    });
    state.sessionId = s.session_id;
    state.lastPick = null;
    document.getElementById("impressions").textContent = "0";
    document.getElementById("clicks").textContent = "0";
    document.getElementById("ctr").textContent = "0%";
    document.getElementById("items").innerHTML = "";
    document.getElementById("why-pick").className = "why-pick-empty";
    document.getElementById("why-pick").textContent =
      "Click an item to see the bandit's score breakdown.";
    state.rewardChart.data.labels = [];
    state.rewardChart.data.datasets[0].data = [];
    state.rewardChart.update();
    state.weightsChart.data.datasets[0].data = state.featureLabels.map(() => 0);
    state.weightsChart.data.datasets[0].stds = [];
    state.weightsChart.update();
    await loadFeed(state.batchSize);
  } finally {
    refreshButton.disabled = false;
    refreshButton.textContent = "Fresh articles";
  }
}

async function loadFeed(k = state.batchSize) {
  const data = await api(`/api/feed/${state.sessionId}?k=${k}`);
  const container = document.getElementById("items");
  data.items.forEach((it) => container.appendChild(renderItem(it)));
}

function renderItem(item) {
  const div = document.createElement("div");
  const score = matchScore(item);
  const decision = item.decision_label || "Recommended";
  const rankLabel = item.rank_label || `Predicted #${item.rank + 1} for you`;
  const reason = item.ranking_reason || `Ranked high for ${item.dominant_topic} signals.`;
  const articleUrl = item.article_url || item.url || `/article/${item.id}`;
  const fallbackImage = articleImageSrc(item);
  const imageSrc = fallbackImage;
  div.className = "item";
  div.dataset.itemId = item.id;
  div.innerHTML = `
    <div class="item-visual">
      <img class="item-image" src="${escapeHtml(imageSrc)}" alt="${escapeHtml(item.dominant_topic)} article artwork" loading="lazy" onerror="this.onerror=null;this.src='${escapeHtml(fallbackImage)}';">
      <div class="rank-badge">${escapeHtml(rankLabel)}</div>
    </div>
    <div class="item-body">
      <div class="recommendation-row">
        <span class="decision-pill decision-${decisionClass(decision)}">${escapeHtml(decision)}</span>
        <span class="match-number">${score}% match</span>
      </div>
      <div class="match-meter" aria-label="${score}% match score">
        <span style="width: ${score}%"></span>
      </div>
      <div class="item-title">${escapeHtml(item.title)}</div>
      <p class="rank-reason">${escapeHtml(reason)}</p>
      <div class="item-meta">model score ${formatScore(item.score_breakdown)} · ${escapeHtml(item.source)}</div>
      <div class="item-tags">
        <span class="tag">${escapeHtml(item.dominant_topic)}</span>
        <span class="tag">${escapeHtml(item.length_bucket)}</span>
      </div>
      <div class="item-snippet">${escapeHtml(item.snippet)}</div>
      <div class="item-actions">
        <button class="like" data-reward="1">\u{1F44D} Click</button>
        <button class="skip" data-reward="0">Skip</button>
        <a class="open-article" href="${escapeHtml(articleUrl)}" target="_blank" rel="noopener">Open article</a>
      </div>
    </div>
  `;
  div.querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () =>
      recordEvent(item, parseInt(b.dataset.reward, 10), div),
    );
  });
  return div;
}

async function recordEvent(item, reward, el) {
  if (el.dataset.pending === "true") return;
  el.dataset.pending = "true";
  el.querySelectorAll("button").forEach((button) => {
    button.disabled = true;
  });
  state.lastPick = item;
  el.classList.add(reward ? "flash-good" : "flash-bad");
  setTimeout(() => el.remove(), 380);
  await api("/api/event", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: state.sessionId,
      item_id: item.id,
      reward,
    }),
  });
  await refreshStats();
  const data = await api(`/api/feed/${state.sessionId}?k=1`);
  data.items.forEach((it) =>
    document.getElementById("items").appendChild(renderItem(it)),
  );
  renderWhyPick();
}

async function refreshStats() {
  const s = await api(`/api/stats/${state.sessionId}`);
  document.getElementById("impressions").textContent = String(s.n_impressions);
  document.getElementById("clicks").textContent = String(s.n_clicks);
  document.getElementById("ctr").textContent = `${(s.ctr * 100).toFixed(0)}%`;

  const beliefs = s.beliefs || {};
  const theta = beliefs.theta || [];
  const stds = beliefs.theta_std || [];
  const showN = Math.min(theta.length, state.featureLabels.length);
  if (showN > 0) {
    state.weightsChart.data.labels = state.featureLabels.slice(0, showN);
    state.weightsChart.data.datasets[0].data = theta.slice(0, showN);
    state.weightsChart.data.datasets[0].stds = stds.slice(0, showN);
  } else {
    // Neural-LinUCB exposes embedding-space weights, not topic-space.
    state.weightsChart.data.labels = theta.map((_, i) => `z${i}`);
    state.weightsChart.data.datasets[0].data = theta;
    state.weightsChart.data.datasets[0].stds = stds;
  }
  state.weightsChart.update();

  let cum = 0;
  const cumData = (s.rewards || []).map((r) => (cum += r));
  state.rewardChart.data.labels = cumData.map((_, i) => i + 1);
  state.rewardChart.data.datasets[0].data = cumData;
  state.rewardChart.update();
}

function renderWhyPick() {
  const pick = state.lastPick;
  if (!pick) return;
  const b = pick.score_breakdown || {};
  const target = document.getElementById("why-pick");
  target.classList.remove("why-pick-empty");
  const rows = [];
  rows.push(row("Item", pick.title.length > 48 ? pick.title.slice(0, 48) + "…" : pick.title));
  rows.push(row("Dominant topic", pick.dominant_topic));
  if ("exploit" in b && "explore" in b) {
    rows.push(row("Exploitation (x·θ)", b.exploit.toFixed(3)));
    rows.push(row("Exploration (α√(x'A⁻¹x))", b.explore.toFixed(3)));
    rows.push(row("Total UCB", b.score.toFixed(3)));
  } else if ("mean" in b && "std" in b) {
    rows.push(row("Posterior mean", b.mean.toFixed(3)));
    rows.push(row("Posterior std", b.std.toFixed(3)));
  } else if ("score" in b) {
    rows.push(row("Score", b.score.toFixed(3)));
  }
  target.innerHTML = rows.join("");
}

function row(label, value) {
  return `<div class="why-row"><span class="why-label">${escapeHtml(label)}</span><span class="why-value">${escapeHtml(value)}</span></div>`;
}

init().catch((err) => {
  console.error(err);
  document.body.innerHTML =
    `<pre style="color:#f85149;padding:2rem;font-family:monospace">Init error: ${escapeHtml(err.message)}</pre>`;
});
