/* Hexo NN — unified web UI */

const HEX_SIZE = 28;
const SQ3 = Math.sqrt(3);

const PATH_TO_TAB = {
  "/": "play",
  "/play": "play",
  "/train": "train",
  "/evaluate": "evaluate",
  "/punish": "punish",
  "/benchmark": "benchmark",
  "/about": "about",
};

// --- Router ---

function activeTab() {
  return PATH_TO_TAB[window.location.pathname] || "play";
}

function showTab(name) {
  document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
  const panel = document.getElementById(`panel-${name}`);
  if (panel) panel.classList.add("active");
  document.querySelectorAll(`.tab[data-tab="${name}"]`).forEach((t) => t.classList.add("active"));
}

window.addEventListener("popstate", () => showTab(activeTab()));
showTab(activeTab());

// --- Hex board ---

function axialToPixel(q, r) {
  return {
    x: HEX_SIZE * (SQ3 * q + (SQ3 / 2) * r),
    y: HEX_SIZE * (1.5 * r),
  };
}

function drawHex(ctx, x, y, fill, stroke, lineWidth = 1) {
  ctx.beginPath();
  for (let i = 0; i < 6; i++) {
    const angle = (Math.PI / 180) * (60 * i - 30);
    const px = x + HEX_SIZE * Math.cos(angle);
    const py = y + HEX_SIZE * Math.sin(angle);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; ctx.stroke(); }
}

class BoardView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.state = null;
    this.offset = { x: 450, y: 350 };
    canvas.addEventListener("click", (e) => this.onClick(e));
  }

  setState(state) {
    this.state = state;
    this.render();
  }

  render() {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!this.state) return;

    const stones = this.state.stones || {};
    const analysis = this.state.analysis || {};
    const set = (arr) => new Set((arr || []).map((m) => `${m.q},${m.r}`));
    const ourWins = set(analysis.our_winning_moves);
    const oppWins = set(analysis.opp_winning_moves);
    const ourThreats = set(analysis.our_threats);
    const oppThreats = set(analysis.opp_threats);
    const legal = new Set((this.state.legal_moves || []).map((m) => `${m.q},${m.r}`));

    const allCoords = [
      ...Object.keys(stones).map((k) => k.split(",").map(Number)),
      ...(this.state.legal_moves || []).map((m) => [m.q, m.r]),
      ...(analysis.our_threats || []).map((m) => [m.q, m.r]),
      ...(analysis.opp_threats || []).map((m) => [m.q, m.r]),
    ];
    if (!allCoords.length) allCoords.push([0, 0]);

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    const cells = new Map();
    for (const [q, r] of allCoords) {
      const { x, y } = axialToPixel(q, r);
      const px = x + this.offset.x;
      const py = y + this.offset.y;
      minX = Math.min(minX, px); maxX = Math.max(maxX, px);
      minY = Math.min(minY, py); maxY = Math.max(maxY, py);
      cells.set(`${q},${r}`, { q, r, px, py });
    }
    const shiftX = w / 2 - (minX + maxX) / 2;
    const shiftY = h / 2 - (minY + maxY) / 2;

    const human = this.state.human_player;
    const cur = this.state.current_player;
    const watch = this.state.mode === "watch";

    for (const [key, cell] of cells) {
      cell.px += shiftX;
      cell.py += shiftY;
      let fill = "#1e2a3a";
      let stroke = "#2d3a4f";
      if (ourWins.has(key)) { fill = "rgba(255,200,80,0.45)"; stroke = "#ffc850"; }
      else if (oppWins.has(key)) { fill = "rgba(255,80,80,0.4)"; stroke = "#ff5050"; }
      else if (ourThreats.has(key)) { fill = "rgba(100,220,140,0.3)"; stroke = "#64dc8c"; }
      else if (oppThreats.has(key)) { fill = "rgba(255,120,120,0.28)"; stroke = "#ff7878"; }
      else if (
        legal.has(key) &&
        !watch &&
        cur === human
      ) {
        fill = "rgba(94,177,255,0.25)";
        stroke = "#5eb1ff";
      }
      drawHex(ctx, cell.px, cell.py, fill, stroke);
      const player = stones[key];
      if (player !== undefined) {
        const color = player === 0 ? "#ff6b6b" : "#4ecdc4";
        drawHex(ctx, cell.px, cell.py, color, "#0f1419", 2);
      }
    }
    this._cells = cells;
  }

  onClick(e) {
    if (!this.state || this.state.is_over || this.state.mode === "watch") return;
    if (this.state.current_player !== this.state.human_player) return;
    const rect = this.canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (this.canvas.width / rect.width);
    const my = (e.clientY - rect.top) * (this.canvas.height / rect.height);
    let best = null, bestD = HEX_SIZE * 1.2;
    for (const [, cell] of this._cells || []) {
      const d = Math.hypot(mx - cell.px, my - cell.py);
      if (d < bestD) { bestD = d; best = cell; }
    }
    if (best) window.dispatchEvent(new CustomEvent("hex-move", { detail: { q: best.q, r: best.r } }));
  }
}

// --- Play ---

const board = new BoardView(document.getElementById("board"));
let sessionId = null;
let thinking = false;
let watchTimer = null;

const statusEl = document.getElementById("status");
const moveLog = document.getElementById("move-log");
const simsInput = document.getElementById("bot-sims");
const simsVal = document.getElementById("bot-sims-val");
const playMode = document.getElementById("play-mode");

simsInput.addEventListener("input", () => { simsVal.textContent = simsInput.value; });

playMode.addEventListener("change", updatePlayModeUI);
function updatePlayModeUI() {
  const watch = playMode.value === "watch";
  document.getElementById("wrap-human-player").classList.toggle("hidden", watch);
  document.getElementById("btn-watch-tick").classList.toggle("hidden", !watch);
  document.getElementById("btn-watch-auto").classList.toggle("hidden", !watch);
  document.getElementById("play-hint").textContent = watch
    ? "HexoBot (X) vs opponent (O). Step or auto-play."
    : "Click highlighted hexes on your turn.";
}
updatePlayModeUI();

function showAnalysis(state) {
  const panel = document.getElementById("analysis");
  const a = state.analysis;
  if (!a || !document.getElementById("use-tactics").checked) {
    panel.classList.add("hidden");
    return;
  }
  panel.classList.remove("hidden");
  document.getElementById("analysis-summary").textContent = a.summary || "";
  const ul = document.getElementById("analysis-details");
  ul.innerHTML = "";
  const lines = [];
  if (a.our_fork) lines.push("Your fork");
  if (a.opp_fork) lines.push("Opponent fork");
  if (a.forced_move) lines.push(`Forced (${a.forced_move.q},${a.forced_move.r})`);
  if (a.nn_value != null) lines.push(`NN: ${a.nn_value.toFixed(2)}`);
  lines.forEach((t) => { const li = document.createElement("li"); li.textContent = t; ul.appendChild(li); });
}

function appendLog(events) {
  for (const ev of events || []) {
    const who = ev.player === 0 ? "P1 X" : "P2 O";
    const d = document.createElement("div");
    d.textContent = `${who} → (${ev.q}, ${ev.r})`;
    moveLog.prepend(d);
  }
}

async function newGame() {
  stopWatchAuto();
  moveLog.innerHTML = "";
  document.querySelector(".board-wrap").classList.add("thinking");
  const res = await fetch("/api/game/new", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      mode: playMode.value,
      human_player: parseInt(document.getElementById("human-player").value, 10),
      bot_sims: parseInt(simsInput.value, 10),
      use_tactics: document.getElementById("use-tactics").checked,
      opponent: document.getElementById("play-opponent").value,
    }),
  });
  const data = await res.json();
  document.querySelector(".board-wrap").classList.remove("thinking");
  sessionId = data.state.session_id;
  board.setState(data.state);
  showAnalysis(data.state);
  appendLog(data.events);
  updateStatus(data.state);
}

function updateStatus(state) {
  if (state.is_over) {
    if (state.winner === null) statusEl.textContent = "Draw.";
    else if (state.mode === "watch") {
      statusEl.textContent = state.winner === 0 ? "HexoBot wins." : `${state.opponent_name} wins.`;
    } else {
      statusEl.textContent = state.winner === state.human_player ? "You win!" : "HexoBot wins.";
    }
    stopWatchAuto();
  } else if (state.mode === "watch") {
    statusEl.textContent = `Watching · P${state.current_player} to move`;
  } else if (state.current_player === state.human_player) {
    const n = state.stones_per_turn - state.stones_this_turn;
    statusEl.textContent = `Your turn — ${n} stone(s)`;
  } else statusEl.textContent = "HexoBot thinking…";
}

async function watchTick() {
  if (!sessionId || thinking) return;
  thinking = true;
  try {
    const res = await fetch(`/api/game/${sessionId}/tick`, { method: "POST" });
    const data = await res.json();
    board.setState(data.state);
    showAnalysis(data.state);
    appendLog(data.events);
    updateStatus(data.state);
  } finally {
    thinking = false;
  }
}

function stopWatchAuto() {
  if (watchTimer) { clearInterval(watchTimer); watchTimer = null; }
}

document.getElementById("btn-new").addEventListener("click", newGame);
document.getElementById("btn-watch-tick").addEventListener("click", watchTick);
document.getElementById("btn-watch-auto").addEventListener("click", () => {
  if (watchTimer) { stopWatchAuto(); return; }
  watchTimer = setInterval(async () => {
    if (!sessionId) return;
    const st = board.state;
    if (st?.is_over) { stopWatchAuto(); return; }
    await watchTick();
  }, 800);
});

window.addEventListener("hex-move", async (e) => {
  if (!sessionId || thinking) return;
  thinking = true;
  document.querySelector(".board-wrap").classList.add("thinking");
  try {
    const res = await fetch(`/api/game/${sessionId}/move`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ q: e.detail.q, r: e.detail.r }),
    });
    const data = await res.json();
    if (data.error) { statusEl.textContent = data.error; return; }
    board.setState(data.state);
    showAnalysis(data.state);
    appendLog(data.events);
    updateStatus(data.state);
  } finally {
    thinking = false;
    document.querySelector(".board-wrap").classList.remove("thinking");
  }
});

// --- Jobs ---

async function pollJob(jobId, outEl, formatter) {
  outEl.textContent = "Running…";
  for (let i = 0; i < 600; i++) {
    const res = await fetch(`/api/eval/jobs/${jobId}`);
    const job = await res.json();
    if (job.status === "running") {
      outEl.textContent = job.progress || "Running…";
      await new Promise((r) => setTimeout(r, 1500));
      continue;
    }
    if (job.status === "error") {
      outEl.textContent = "Error: " + (job.error || "unknown");
      return;
    }
    outEl.textContent = formatter(job.result);
    return;
  }
  outEl.textContent = "Timed out waiting for job.";
}

function formatArena(r) {
  if (!r) return "No result";
  let s = `HexoBot: ${r.hexo}\nGames per matchup: ${r.games_per_matchup}\n\n`;
  for (const [name, m] of Object.entries(r.matchups || {})) {
    s += `${name}: ${(m.win_rate * 100).toFixed(0)}% wins (${m.wins}W-${m.losses}L)\n`;
  }
  return s;
}

function formatPunish(r) {
  if (!r) return "No result";
  return (
    `Opponent: ${r.opponent}\n` +
    `HexoBot: ${r.bot_wins}/${r.games} (${(r.win_rate * 100).toFixed(0)}%)\n` +
    `Weak: ${r.weak_wins}  Draws: ${r.draws}\n` +
    `Avg eval swing: ${r.avg_eval_swing?.toFixed(3) ?? "—"}\n` +
    (r.blunder_punished != null ? `Blunders punished: ${r.blunder_punished}\n` : "")
  );
}

function formatOrca(r) {
  if (!r) return "No result";
  return (
    `${r.hexo}\n` +
    `Budget: Hexo ${r.hexo_sims} sims vs Orca ${r.orca_sims} sims\n` +
    `Result: ${r.hexo_wins}W - ${r.orca_wins}L (${(r.hexo_win_rate * 100).toFixed(0)}% Hexo)\n` +
    `Avg game length: ${r.avg_moves?.toFixed(0)} moves\n\n` +
    `${r.note}\n`
  );
}

document.getElementById("btn-eval-arena").addEventListener("click", async () => {
  const opps = [...document.querySelectorAll('input[name="eval-opp"]:checked')].map((e) => e.value);
  const res = await fetch("/api/eval/arena", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      games: parseInt(document.getElementById("eval-games").value, 10),
      hexo_sims: parseInt(document.getElementById("eval-hexo-sims").value, 10),
      opponents: opps,
    }),
  });
  const { job_id } = await res.json();
  pollJob(job_id, document.getElementById("eval-arena-out"), formatArena);
});

document.getElementById("btn-punish-run").addEventListener("click", async () => {
  const res = await fetch("/api/eval/punish", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      opponent: document.getElementById("punish-opp").value,
      games: parseInt(document.getElementById("punish-games").value, 10),
      hexo_sims: parseInt(document.getElementById("punish-sims").value, 10),
      blunder_rate: parseFloat(document.getElementById("punish-blunder").value),
    }),
  });
  const { job_id } = await res.json();
  pollJob(job_id, document.getElementById("punish-out"), formatPunish);
});

document.getElementById("btn-orca-run").addEventListener("click", async () => {
  const res = await fetch("/api/eval/orca", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      games: parseInt(document.getElementById("orca-games").value, 10),
      hexo_sims: parseInt(document.getElementById("orca-hexo-sims").value, 10),
      orca_sims: parseInt(document.getElementById("orca-sims").value, 10),
      use_tactics: document.getElementById("orca-tactics").checked,
    }),
  });
  const { job_id } = await res.json();
  pollJob(job_id, document.getElementById("orca-out"), formatOrca);
});

// --- Training ---

async function refreshTraining() {
  try {
    const res = await fetch("/api/training/status");
    const data = await res.json();
    document.getElementById("t-running").textContent = data.running ? "Running" : "Stopped";
    document.getElementById("t-running").style.color = data.running ? "#4ecdc4" : "#8b9cb3";
    const ck = data.checkpoint;
    document.getElementById("t-checkpoint").textContent = ck ? `#${ck.iteration} (${ck.path})` : "None";
    document.getElementById("t-pid").textContent = data.pid ?? "—";
    document.getElementById("train-log").textContent = data.log_tail || data.run?.log_tail || "—";
  } catch (e) {
    document.getElementById("train-log").textContent = String(e);
  }
}

document.getElementById("btn-train-start").addEventListener("click", async () => {
  const res = await fetch("/api/training/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      config: document.getElementById("train-config").value,
      games_per_iter: parseInt(document.getElementById("train-games").value, 10),
      mcts_sims: parseInt(document.getElementById("train-sims").value, 10),
      workers: parseInt(document.getElementById("train-workers").value, 10),
      fresh: document.getElementById("train-fresh").checked,
    }),
  });
  const data = await res.json();
  if (!data.ok) alert(data.error || "Could not start");
  refreshTraining();
});

document.getElementById("btn-train-stop").addEventListener("click", async () => {
  await fetch("/api/training/stop", { method: "POST" });
  refreshTraining();
});

// --- About meta ---

async function loadMeta() {
  try {
    const res = await fetch("/api/meta");
    const m = await res.json();
    const sUl = document.getElementById("about-strategies");
    const tUl = document.getElementById("about-tactics");
    if (sUl) {
      sUl.innerHTML = "";
      (m.strategies || []).forEach((s) => {
        const li = document.createElement("li");
        li.innerHTML = `<strong>${s.name}</strong> — ${s.desc}`;
        sUl.appendChild(li);
      });
    }
    if (tUl) {
      tUl.innerHTML = "";
      (m.tactics || []).forEach((t) => {
        const li = document.createElement("li");
        li.textContent = t;
        tUl.appendChild(li);
      });
    }
  } catch (_) { /* ignore */ }
}

setInterval(refreshTraining, 4000);
refreshTraining();
loadMeta();
if (activeTab() === "play") newGame();
