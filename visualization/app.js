/* ═══════════════════════════════════════════════════════════════════════════
   Paradigm Ψ — Topological-Energy Intelligence
   Real-time Canvas Visualization Engine  (vanilla JS, Canvas 2D)
   ═══════════════════════════════════════════════════════════════════════════ */

(() => {
"use strict";

/* ────────────────────────────────────────────────────────────────────────────
   §0  CONSTANTS & CONFIG
   ──────────────────────────────────────────────────────────────────────────── */
const WS_URL          = "ws://localhost:8765";
const ENERGY_HISTORY  = 200;      // data points kept
const LERP_SPEED      = 0.12;     // position/activation interpolation
const BG_PARTICLE_N   = 120;      // atmospheric background particles

const CORE_TYPE_COLORS = {
  IDENTITY:        "hsl(210, 90%, 65%)",
  ASSOCIATION:     "hsl(153, 90%, 55%)",
  NEGATION:        "hsl(340, 85%, 62%)",
  HIERARCHY:       "hsl(48,  95%, 62%)",
  TRANSFORMATION:  "hsl(280, 85%, 65%)",
  RESONANCE:       "hsl(192, 100%, 55%)",
  INHIBITION:      "hsl(27, 100%, 62%)",
  INTEGRATION:     "hsl(312, 70%, 62%)",
  DEFAULT:         "hsl(220, 30%, 55%)",
};

const PHASE_META = {
  FLUID:    { color: "#00d4ff", rgb: "0,212,255",    symbol: "≋", hue: 192 },
  MAGNETIC: { color: "#9b59ff", rgb: "155,89,255",   symbol: "⊛", hue: 262 },
  CRYSTAL:  { color: "#00ff88", rgb: "0,255,136",    symbol: "⬡", hue: 153 },
  PLASMA:   { color: "#ff6b35", rgb: "255,107,53",   symbol: "⚡", hue: 20  },
};

/* ────────────────────────────────────────────────────────────────────────────
   §1  UTILITY FUNCTIONS
   ──────────────────────────────────────────────────────────────────────────── */
const lerp  = (a, b, t) => a + (b - a) * t;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const ease  = t => t < 0.5 ? 2*t*t : -1+(4-2*t)*t;  // ease-in-out quad
const hexToRgb = hex => {
  const m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
  return m ? [parseInt(m[1],16), parseInt(m[2],16), parseInt(m[3],16)] : [255,255,255];
};
const hslStr = (h,s,l,a) => a !== undefined ? `hsla(${h},${s}%,${l}%,${a})` : `hsl(${h},${s}%,${l}%)`;

/* ────────────────────────────────────────────────────────────────────────────
   §2  APPLICATION STATE
   ──────────────────────────────────────────────────────────────────────────── */
let ws = null;
let connected = false;
let reconnectDelay = 500;
let paused = false;

// Latest state from server
let serverState = null;

// Interpolated render state
let cores    = [];       // { id, label, type, x, y, targetX, targetY, activation, targetAct, fieldRadius, phase, oscillation, energy }
let edges    = [];       // { source, target, strength, active }
let coreMap  = {};       // id → index

let currentPhase = "FLUID";
let temperature  = 1.0;
let stepCount    = 0;
let betti        = [0, 0, 0];
let temporal     = {};

// Energy history
let energyHistory = {
  tension:       [],
  uncertainty:   [],
  contradiction: [],
  kinetic:       [],
};

// Background particles
let bgParticles = [];

// Mouse
let mouseX = -1, mouseY = -1;
let hoveredCore = -1;

// FPS tracking
let frameCount = 0;
let fpsTimer   = 0;
let fps        = 0;

// Canvas refs
let mainCanvas, mainCtx, energyCanvas, energyCtx;
let canvasW, canvasH, energyW, energyH;

// Phase transition animation
let phaseTransitionT = 0;
let prevPhase = "FLUID";

/* ────────────────────────────────────────────────────────────────────────────
   §3  DOM REFERENCES
   ──────────────────────────────────────────────────────────────────────────── */
const $ = id => document.getElementById(id);

let dom; // populated on init

function cacheDom() {
  dom = {
    overlay:      $("connectionOverlay"),
    connStatus:   $("connectionStatus"),
    coreCount:    $("coreCount"),
    edgeCount:    $("edgeCount"),
    stepCounter:  $("stepCounter"),
    fpsCounter:   $("fpsCounter"),
    phaseLabel:   $("phaseLabel"),
    phaseDot:     $("phaseDot"),
    phaseRing:    $("phaseRing"),
    phaseSymbol:  $("phaseSymbol"),
    phaseName:    $("phaseName"),
    phaseSub:     $("phaseSub"),
    phasePanel:   $("phasePanel"),
    betti0:       $("betti0"),
    betti1:       $("betti1"),
    betti2:       $("betti2"),
    tempSlider:   $("tempSlider"),
    tempValue:    $("tempValue"),
    btnInject:    $("btnInject"),
    btnPerturb:   $("btnPerturb"),
    btnPause:     $("btnPause"),
    btnReset:     $("btnReset"),
    tooltip:      $("tooltip"),
  };
}

/* ────────────────────────────────────────────────────────────────────────────
   §4  WEBSOCKET CONNECTION
   ──────────────────────────────────────────────────────────────────────────── */
function connectWS() {
  dom.connStatus.textContent = "Connecting to engine…";
  dom.overlay.classList.remove("hidden");

  try {
    ws = new WebSocket(WS_URL);
  } catch(e) {
    scheduleReconnect();
    return;
  }

  ws.onopen = () => {
    connected = true;
    reconnectDelay = 500;
    dom.overlay.classList.add("hidden");
    console.log("[Ψ] Connected to engine");
  };

  ws.onmessage = (evt) => {
    try {
      const data = JSON.parse(evt.data);
      if (data.type === "info") {
        console.log("[Ψ info]", data.message);
      } else if (data.type === "error") {
        console.warn("[Ψ error]", data.message);
      } else {
        // Engine state (no type field, has 'step' and 'cores')
        onStateUpdate(data);
      }
    } catch(e) {
      console.error("Parse error:", e);
    }
  };

  ws.onclose = () => {
    connected = false;
    console.log("[Ψ] Disconnected");
    scheduleReconnect();
  };

  ws.onerror = () => {
    ws.close();
  };
}

function scheduleReconnect() {
  dom.connStatus.textContent = `Reconnecting in ${(reconnectDelay/1000).toFixed(1)}s…`;
  dom.overlay.classList.remove("hidden");
  setTimeout(() => {
    reconnectDelay = Math.min(reconnectDelay * 1.5, 10000);
    connectWS();
  }, reconnectDelay);
}

function sendCommand(cmd) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(cmd));
  }
}

/* ────────────────────────────────────────────────────────────────────────────
   §5  STATE UPDATE HANDLER
   ──────────────────────────────────────────────────────────────────────────── */
function onStateUpdate(state) {
  serverState = state;
  stepCount   = state.step || 0;
  paused      = state.paused || false;

  // Extract betti from topology sub-object
  betti = (state.topology && state.topology.betti) || state.betti || [0,0,0];

  // Extract temperature from phase sub-object or root
  temperature = (state.phase && state.phase.temperature) || state.temperature || 1.0;

  // Temporal hierarchy
  temporal = state.temporal || {};

  // Phase — engine returns {current: "fluid", order_parameter: ...}
  let phaseName = "FLUID";
  if (state.phase) {
    if (typeof state.phase === "string") phaseName = state.phase;
    else if (state.phase.current) phaseName = state.phase.current;
    else if (state.phase.name) phaseName = state.phase.name;
  }
  phaseName = phaseName.toUpperCase();
  if (phaseName !== currentPhase) {
    prevPhase = currentPhase;
    currentPhase = phaseName;
    phaseTransitionT = 0;
    updatePhaseUI();
  }

  // Update / create cores with interpolation targets
  const newCoreMap = {};
  const incomingCores = state.cores || [];

  // Projection: 3D → 2D (use x,y; ignore z or flatten)
  const margin = 60;
  const projW = canvasW - margin * 2;
  const projH = canvasH - margin * 2;

  // Find bounds of positions for normalizing
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const c of incomingCores) {
    const pos = c.position || [0,0,0];
    if (pos[0] < minX) minX = pos[0];
    if (pos[0] > maxX) maxX = pos[0];
    if (pos[1] < minY) minY = pos[1];
    if (pos[1] > maxY) maxY = pos[1];
  }
  const rangeX = maxX - minX || 1;
  const rangeY = maxY - minY || 1;

  for (let i = 0; i < incomingCores.length; i++) {
    const sc = incomingCores[i];
    const pos = sc.position || [0,0,0];
    const tx = margin + ((pos[0] - minX) / rangeX) * projW;
    const ty = margin + ((pos[1] - minY) / rangeY) * projH;

    const existing = coreMap[sc.id];
    if (existing !== undefined) {
      // Update targets
      cores[existing].targetX   = tx;
      cores[existing].targetY   = ty;
      cores[existing].targetAct = sc.activation || 0;
      cores[existing].fieldRadius = sc.field_radius || 0.1;
      cores[existing].phase     = sc.phase || 0;
      cores[existing].oscillation = sc.oscillation || sc.phase || 0;
      cores[existing].energy    = sc.energy || 0;
      cores[existing].label     = sc.label || '';
      cores[existing].type      = sc.core_type || "DEFAULT";
      newCoreMap[sc.id] = existing;
    } else {
      // New core
      const idx = cores.length;
      cores.push({
        id:          sc.id,
        label:       sc.label || `Core ${sc.id}`,
        type:        sc.core_type || "DEFAULT",
        x:           tx, y: ty,
        targetX:     tx, targetY: ty,
        activation:  sc.activation || 0,
        targetAct:   sc.activation || 0,
        fieldRadius: sc.field_radius || 0.1,
        phase:       sc.phase || 0,
        oscillation: sc.oscillation || sc.phase || 0,
        energy:      sc.energy || 0,
      });
      newCoreMap[sc.id] = idx;
    }
  }
  coreMap = newCoreMap;

  // Edges — engine sends arrays [id1, id2, strength]
  const rawEdges = state.edges || [];
  edges = rawEdges.map(e => {
    if (Array.isArray(e)) {
      return { source: e[0], target: e[1], strength: e[2] || 0.5, active: true };
    }
    return { source: e.source, target: e.target, strength: e.strength || 0.5, active: e.active !== false };
  });

  // Energy history
  const en = state.energy || {};
  pushHistory("tension",       en.tension       || 0);
  pushHistory("uncertainty",   en.uncertainty   || 0);
  pushHistory("contradiction", en.contradiction || 0);
  pushHistory("kinetic",       en.kinetic       || 0);

  // Update DOM counters
  dom.coreCount.textContent   = `${incomingCores.length} cores`;
  dom.edgeCount.textContent   = `${edges.length} edges`;
  dom.stepCounter.textContent = `Step ${stepCount}`;
  dom.tempSlider.value        = temperature;
  dom.tempValue.textContent   = temperature.toFixed(2);

  // Betti UI
  updateBettiUI();
  updateTemporalUI();
  updatePauseButton();
}

function pushHistory(key, val) {
  energyHistory[key].push(val);
  if (energyHistory[key].length > ENERGY_HISTORY) energyHistory[key].shift();
}

/* ────────────────────────────────────────────────────────────────────────────
   §6  UI UPDATE HELPERS
   ──────────────────────────────────────────────────────────────────────────── */
function updatePhaseUI() {
  const meta = PHASE_META[currentPhase] || PHASE_META.FLUID;
  document.documentElement.style.setProperty("--phase-color", meta.color);
  document.documentElement.style.setProperty("--phase-rgb", meta.rgb);

  dom.phaseLabel.textContent  = currentPhase;
  dom.phaseName.textContent   = currentPhase;
  dom.phaseSymbol.textContent = meta.symbol;
  dom.phaseSub.textContent    = `T = ${temperature.toFixed(2)}`;

  dom.phaseRing.style.borderColor = meta.color;
  dom.phaseRing.style.boxShadow   = `0 0 28px rgba(${meta.rgb},0.3), inset 0 0 20px rgba(${meta.rgb},0.08)`;
}

function updateBettiUI() {
  const b0 = betti[0] || 0, b1 = betti[1] || 0, b2 = betti[2] || 0;
  dom.betti0.querySelector(".betti-value").textContent = b0;
  dom.betti1.querySelector(".betti-value").textContent = b1;
  dom.betti2.querySelector(".betti-value").textContent = b2;

  dom.betti0.className = "betti-card";
  dom.betti1.className = "betti-card" + (b1 > 0 ? " warn" : "");
  dom.betti2.className = "betti-card" + (b2 > 0 ? " alert" : "");
}

function updateTemporalUI() {
  const levels = ["MICRO","MESO","MACRO","META","ULTRA"];
  for (const lv of levels) {
    const bar = $(`bar${lv}`);
    if (!bar) continue;
    let val = 0;
    // temporal[lv] is an object like {tau, state, oscillation, ...}
    const lvData = temporal[lv] || temporal[lv.toLowerCase()];
    if (lvData && typeof lvData === "object") {
      // Use oscillation value mapped to [0,1]
      val = (lvData.oscillation !== undefined) ? (lvData.oscillation + 1) / 2 : 0;
    } else if (typeof lvData === "number") {
      val = lvData;
    }
    val = clamp(val, 0, 1);
    bar.style.width = (val * 100).toFixed(1) + "%";
  }
}

function updatePauseButton() {
  dom.btnPause.textContent = paused ? "▶ Resume" : "⏸ Pause";
}

/* ────────────────────────────────────────────────────────────────────────────
   §7  BACKGROUND PARTICLES
   ──────────────────────────────────────────────────────────────────────────── */
function initBgParticles() {
  bgParticles = [];
  for (let i = 0; i < BG_PARTICLE_N; i++) {
    bgParticles.push({
      x:  Math.random() * canvasW,
      y:  Math.random() * canvasH,
      vx: (Math.random() - 0.5) * 0.15,
      vy: (Math.random() - 0.5) * 0.15,
      r:  Math.random() * 1.2 + 0.3,
      a:  Math.random() * 0.15 + 0.03,
    });
  }
}

function updateBgParticles() {
  for (const p of bgParticles) {
    p.x += p.vx;
    p.y += p.vy;
    if (p.x < 0) p.x = canvasW;
    if (p.x > canvasW) p.x = 0;
    if (p.y < 0) p.y = canvasH;
    if (p.y > canvasH) p.y = 0;
  }
}

function drawBgParticles(ctx) {
  for (const p of bgParticles) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(255,255,255,${p.a})`;
    ctx.fill();
  }
}

/* ────────────────────────────────────────────────────────────────────────────
   §8  PHASE BACKGROUND EFFECTS
   ──────────────────────────────────────────────────────────────────────────── */
let phaseTime = 0;

function drawPhaseEffect(ctx, dt) {
  phaseTime += dt;
  const meta = PHASE_META[currentPhase] || PHASE_META.FLUID;
  const [r, g, b] = hexToRgb(meta.color);

  ctx.save();

  switch (currentPhase) {
    case "FLUID":
      drawFluidEffect(ctx, r, g, b);
      break;
    case "MAGNETIC":
      drawMagneticEffect(ctx, r, g, b);
      break;
    case "CRYSTAL":
      drawCrystalEffect(ctx, r, g, b);
      break;
    case "PLASMA":
      drawPlasmaEffect(ctx, r, g, b);
      break;
  }

  ctx.restore();
}

function drawFluidEffect(ctx, r, g, b) {
  // Gentle wavy horizontal lines
  ctx.strokeStyle = `rgba(${r},${g},${b},0.025)`;
  ctx.lineWidth = 1;
  for (let y = 0; y < canvasH; y += 40) {
    ctx.beginPath();
    for (let x = 0; x <= canvasW; x += 4) {
      const dy = Math.sin(x * 0.008 + phaseTime * 0.8 + y * 0.02) * 12;
      if (x === 0) ctx.moveTo(x, y + dy);
      else ctx.lineTo(x, y + dy);
    }
    ctx.stroke();
  }
}

function drawMagneticEffect(ctx, r, g, b) {
  // Field lines radiating from centre clusters
  const cx = canvasW / 2, cy = canvasH / 2;
  ctx.strokeStyle = `rgba(${r},${g},${b},0.018)`;
  ctx.lineWidth = 0.8;
  for (let i = 0; i < 24; i++) {
    const angle = (i / 24) * Math.PI * 2 + phaseTime * 0.15;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    const len = Math.min(canvasW, canvasH) * 0.45;
    const endX = cx + Math.cos(angle) * len;
    const endY = cy + Math.sin(angle) * len;
    // Curved field line
    const cpx = cx + Math.cos(angle + 0.3) * len * 0.6;
    const cpy = cy + Math.sin(angle + 0.3) * len * 0.6;
    ctx.quadraticCurveTo(cpx, cpy, endX, endY);
    ctx.stroke();
  }
}

function drawCrystalEffect(ctx, r, g, b) {
  // Geometric hex grid overlay
  ctx.strokeStyle = `rgba(${r},${g},${b},0.02)`;
  ctx.lineWidth = 0.5;
  const size = 60;
  const h = size * Math.sqrt(3);
  for (let row = -1; row < canvasH / h + 1; row++) {
    for (let col = -1; col < canvasW / (size * 1.5) + 1; col++) {
      const cx = col * size * 1.5;
      const cy = row * h + (col % 2 ? h / 2 : 0);
      drawHexagon(ctx, cx, cy, size * 0.48);
    }
  }
}

function drawHexagon(ctx, cx, cy, r) {
  ctx.beginPath();
  for (let i = 0; i < 6; i++) {
    const a = (Math.PI / 3) * i - Math.PI / 6;
    const px = cx + r * Math.cos(a);
    const py = cy + r * Math.sin(a);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.stroke();
}

function drawPlasmaEffect(ctx, r, g, b) {
  // Sparks / lightning between random pairs
  if (cores.length < 2) return;
  ctx.strokeStyle = `rgba(${r},${g},${b},0.06)`;
  ctx.lineWidth = 0.6;
  const numSparks = Math.min(8, Math.floor(cores.length / 4));
  for (let s = 0; s < numSparks; s++) {
    const idx = Math.floor((phaseTime * 3 + s * 17) % cores.length);
    const jdx = Math.floor((phaseTime * 5 + s * 31 + 7) % cores.length);
    if (idx === jdx) continue;
    const a = cores[idx], bCore = cores[jdx];
    if (!a || !bCore) continue;
    drawLightning(ctx, a.x, a.y, bCore.x, bCore.y, 4);
  }
}

function drawLightning(ctx, x1, y1, x2, y2, depth) {
  if (depth <= 0) {
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    return;
  }
  const mx = (x1 + x2) / 2 + (Math.random() - 0.5) * 30;
  const my = (y1 + y2) / 2 + (Math.random() - 0.5) * 30;
  drawLightning(ctx, x1, y1, mx, my, depth - 1);
  drawLightning(ctx, mx, my, x2, y2, depth - 1);
}

/* ────────────────────────────────────────────────────────────────────────────
   §9  MAIN CANVAS RENDERER
   ──────────────────────────────────────────────────────────────────────────── */
function interpolateCores() {
  for (const c of cores) {
    c.x          = lerp(c.x, c.targetX, LERP_SPEED);
    c.y          = lerp(c.y, c.targetY, LERP_SPEED);
    c.activation = lerp(c.activation, c.targetAct, LERP_SPEED);
  }
}

function renderMain(dt) {
  const ctx = mainCtx;
  ctx.clearRect(0, 0, canvasW, canvasH);

  // Background gradient
  const grad = ctx.createRadialGradient(canvasW/2, canvasH/2, 0, canvasW/2, canvasH/2, canvasW * 0.7);
  const meta = PHASE_META[currentPhase] || PHASE_META.FLUID;
  grad.addColorStop(0, `rgba(${meta.rgb}, 0.012)`);
  grad.addColorStop(1, "transparent");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, canvasW, canvasH);

  // Phase-specific background effect
  drawPhaseEffect(ctx, dt);

  // Background particles
  updateBgParticles();
  drawBgParticles(ctx);

  // Edges
  drawEdges(ctx);

  // Core field auras
  drawCoreAuras(ctx);

  // Core particles
  drawCores(ctx);

  // Hover tooltip
  updateHover();
}

function drawEdges(ctx) {
  const dashOffset = (performance.now() / 40) % 20;

  for (const e of edges) {
    const si = coreMap[e.source];
    const ti = coreMap[e.target];
    if (si === undefined || ti === undefined) continue;
    const a = cores[si], b = cores[ti];

    const alpha = clamp(e.strength * 0.45, 0.02, 0.3);
    ctx.strokeStyle = `rgba(255,255,255,${alpha})`;
    ctx.lineWidth = clamp(e.strength * 2.5, 0.3, 3);

    if (e.active) {
      ctx.setLineDash([6, 8]);
      ctx.lineDashOffset = -dashOffset;
    } else {
      ctx.setLineDash([]);
    }

    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }
  ctx.setLineDash([]);
}

function drawCoreAuras(ctx) {
  for (const c of cores) {
    const radius = clamp(c.fieldRadius * 200, 10, 120);
    const act = clamp(c.activation, 0, 1);
    const colorStr = CORE_TYPE_COLORS[c.type] || CORE_TYPE_COLORS.DEFAULT;

    // Parse hsl to get components — quick regex
    const m = colorStr.match(/hsl[a]?\((\d+),\s*(\d+)%,\s*(\d+)%/);
    if (!m) continue;
    const [, h, s, l] = m;

    // Pulsing aura
    const pulse = 0.5 + 0.5 * Math.sin(c.oscillation + performance.now() * 0.003);
    const auraAlpha = act * 0.08 * pulse;

    const grad = ctx.createRadialGradient(c.x, c.y, 0, c.x, c.y, radius);
    grad.addColorStop(0, `hsla(${h},${s}%,${l}%,${auraAlpha})`);
    grad.addColorStop(0.5, `hsla(${h},${s}%,${l}%,${auraAlpha * 0.3})`);
    grad.addColorStop(1, `hsla(${h},${s}%,${l}%,0)`);

    ctx.beginPath();
    ctx.arc(c.x, c.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();
  }
}

function drawCores(ctx) {
  for (let i = 0; i < cores.length; i++) {
    const c = cores[i];
    const act = clamp(c.activation, 0, 1);
    const baseSize = lerp(3, 15, act);
    const colorStr = CORE_TYPE_COLORS[c.type] || CORE_TYPE_COLORS.DEFAULT;

    // Parse hsl
    const m = colorStr.match(/hsl[a]?\((\d+),\s*(\d+)%,\s*(\d+)%/);
    if (!m) continue;
    const [, h, s, l] = m;

    // Inner glow pulse
    const pulse = 0.6 + 0.4 * Math.sin(c.phase + performance.now() * 0.004);

    // Outer glow
    const glowSize = baseSize + 4;
    const glowGrad = ctx.createRadialGradient(c.x, c.y, baseSize * 0.3, c.x, c.y, glowSize);
    glowGrad.addColorStop(0, `hsla(${h},${s}%,${+l+15}%,${0.6 * pulse})`);
    glowGrad.addColorStop(1, `hsla(${h},${s}%,${l}%,0)`);
    ctx.beginPath();
    ctx.arc(c.x, c.y, glowSize, 0, Math.PI * 2);
    ctx.fillStyle = glowGrad;
    ctx.fill();

    // Core dot
    ctx.beginPath();
    ctx.arc(c.x, c.y, baseSize, 0, Math.PI * 2);
    const coreGrad = ctx.createRadialGradient(c.x - baseSize * 0.25, c.y - baseSize * 0.25, 0, c.x, c.y, baseSize);
    coreGrad.addColorStop(0, `hsla(${h},${Math.max(0,s-10)}%,${Math.min(95,+l+25)}%,${0.9 * pulse})`);
    coreGrad.addColorStop(0.7, `hsla(${h},${s}%,${l}%,0.85)`);
    coreGrad.addColorStop(1, `hsla(${h},${s}%,${Math.max(0,l-10)}%,0.7)`);
    ctx.fillStyle = coreGrad;
    ctx.fill();

    // Highlight if hovered
    if (i === hoveredCore) {
      ctx.strokeStyle = `hsla(${h},${s}%,${l}%,0.8)`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(c.x, c.y, baseSize + 6, 0, Math.PI * 2);
      ctx.stroke();
    }
  }
}

/* ────────────────────────────────────────────────────────────────────────────
   §10  TOOLTIP / HOVER
   ──────────────────────────────────────────────────────────────────────────── */
function updateHover() {
  if (mouseX < 0 || mouseY < 0) {
    hideTooltip();
    return;
  }

  let closest = -1, closestDist = Infinity;
  for (let i = 0; i < cores.length; i++) {
    const c = cores[i];
    const dx = c.x - mouseX, dy = c.y - mouseY;
    const d = Math.sqrt(dx*dx + dy*dy);
    const hitR = clamp(lerp(3,15, clamp(c.activation,0,1)), 3, 15) + 8;
    if (d < hitR && d < closestDist) {
      closestDist = d;
      closest = i;
    }
  }

  hoveredCore = closest;
  if (closest >= 0) {
    showTooltip(cores[closest]);
  } else {
    hideTooltip();
  }
}

function showTooltip(c) {
  const tt = dom.tooltip;
  tt.innerHTML = `
    <div class="tt-label">${c.label}</div>
    <div class="tt-row"><span class="tt-key">Type</span><span class="tt-val">${c.type}</span></div>
    <div class="tt-row"><span class="tt-key">Activation</span><span class="tt-val">${c.activation.toFixed(3)}</span></div>
    <div class="tt-row"><span class="tt-key">Energy</span><span class="tt-val">${c.energy.toFixed(3)}</span></div>
    <div class="tt-row"><span class="tt-key">Field r</span><span class="tt-val">${c.fieldRadius.toFixed(3)}</span></div>
  `;
  tt.style.left = (mouseX + 16) + "px";
  tt.style.top  = (mouseY - 10) + "px";
  tt.classList.add("visible");
}

function hideTooltip() {
  dom.tooltip.classList.remove("visible");
}

/* ────────────────────────────────────────────────────────────────────────────
   §11  ENERGY CHART
   ──────────────────────────────────────────────────────────────────────────── */
function renderEnergyChart() {
  const ctx = energyCtx;
  const w = energyW, h = energyH;
  ctx.clearRect(0, 0, w, h);

  // Background
  ctx.fillStyle = "rgba(0,0,0,0.15)";
  ctx.fillRect(0, 0, w, h);

  // Determine Y scale
  let maxY = 0.01;
  for (const key of ["tension","uncertainty","contradiction","kinetic"]) {
    for (const v of energyHistory[key]) {
      if (v > maxY) maxY = v;
    }
  }
  maxY *= 1.15;

  // Draw stacked areas (bottom-up)
  const layers = [
    { key: "kinetic",       color: "rgba(224,224,224,0.15)", line: "rgba(224,224,224,0.5)" },
    { key: "contradiction", color: "rgba(255,212,59,0.18)",  line: "rgba(255,212,59,0.55)" },
    { key: "uncertainty",   color: "rgba(77,171,247,0.18)",  line: "rgba(77,171,247,0.55)" },
    { key: "tension",       color: "rgba(255,77,109,0.20)",  line: "rgba(255,77,109,0.6)"  },
  ];

  const n = energyHistory.tension.length;
  if (n < 2) return;
  const dx = w / (ENERGY_HISTORY - 1);

  // Compute stacked values
  const stacked = layers.map(l => energyHistory[l.key].slice());
  // Accumulate from bottom
  for (let s = 1; s < stacked.length; s++) {
    for (let i = 0; i < n; i++) {
      stacked[s][i] = (stacked[s][i] || 0) + (stacked[s-1][i] || 0);
    }
  }

  for (let s = stacked.length - 1; s >= 0; s--) {
    const vals = stacked[s];
    const prev = s > 0 ? stacked[s-1] : null;

    // Fill
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = i * dx;
      const y = h - (vals[i] / maxY) * (h - 4);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    // Close back along bottom (previous layer or baseline)
    for (let i = n - 1; i >= 0; i--) {
      const x = i * dx;
      const y = prev ? h - (prev[i] / maxY) * (h - 4) : h;
      ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = layers[s].color;
    ctx.fill();

    // Line
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = i * dx;
      const y = h - (vals[i] / maxY) * (h - 4);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = layers[s].line;
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  // Subtle top line
  ctx.strokeStyle = "rgba(255,255,255,0.04)";
  ctx.lineWidth = 0.5;
  ctx.strokeRect(0, 0, w, h);
}

/* ────────────────────────────────────────────────────────────────────────────
   §12  RESIZE HANDLER
   ──────────────────────────────────────────────────────────────────────────── */
function resizeCanvases() {
  // Main canvas
  const mainArea = mainCanvas.parentElement;
  canvasW = mainArea.clientWidth;
  canvasH = mainArea.clientHeight;
  mainCanvas.width  = canvasW * devicePixelRatio;
  mainCanvas.height = canvasH * devicePixelRatio;
  mainCanvas.style.width  = canvasW + "px";
  mainCanvas.style.height = canvasH + "px";
  mainCtx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);

  // Energy canvas
  const ecRect = energyCanvas.getBoundingClientRect();
  energyW = ecRect.width;
  energyH = ecRect.height;
  energyCanvas.width  = energyW * devicePixelRatio;
  energyCanvas.height = energyH * devicePixelRatio;
  energyCanvas.style.width  = energyW + "px";
  energyCanvas.style.height = energyH + "px";
  energyCtx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);

  initBgParticles();
}

/* ────────────────────────────────────────────────────────────────────────────
   §13  MAIN ANIMATION LOOP
   ──────────────────────────────────────────────────────────────────────────── */
let lastTime = 0;

function animationLoop(timestamp) {
  requestAnimationFrame(animationLoop);

  const dt = Math.min((timestamp - lastTime) / 1000, 0.1);
  lastTime = timestamp;

  // FPS counter
  frameCount++;
  fpsTimer += dt;
  if (fpsTimer >= 1) {
    fps = Math.round(frameCount / fpsTimer);
    dom.fpsCounter.textContent = fps + " fps";
    frameCount = 0;
    fpsTimer = 0;
  }

  // Phase transition
  if (phaseTransitionT < 1) {
    phaseTransitionT = Math.min(1, phaseTransitionT + dt * 2);
  }

  // Interpolate core positions / activations
  interpolateCores();

  // Render
  renderMain(dt);
  renderEnergyChart();
}

/* ────────────────────────────────────────────────────────────────────────────
   §14  EVENT LISTENERS
   ──────────────────────────────────────────────────────────────────────────── */
function setupEvents() {
  // Mouse tracking on main canvas
  mainCanvas.addEventListener("mousemove", e => {
    const rect = mainCanvas.getBoundingClientRect();
    mouseX = e.clientX - rect.left;
    mouseY = e.clientY - rect.top;
  });
  mainCanvas.addEventListener("mouseleave", () => {
    mouseX = mouseY = -1;
    hoveredCore = -1;
    hideTooltip();
  });

  // Click to inject concept at position
  mainCanvas.addEventListener("click", e => {
    if (hoveredCore >= 0) return; // clicking existing core — do nothing special for now
    const rect = mainCanvas.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    const label = prompt("Concept label:", "new_concept");
    if (label) {
      // Convert canvas coords → approximate 3D position
      const px = (cx / canvasW) * 2 - 1;
      const py = (cy / canvasH) * 2 - 1;
      sendCommand({ command: "inject_concept", label, position: [px, py, 0] });
    }
  });

  // Temperature slider
  dom.tempSlider.addEventListener("input", e => {
    const val = parseFloat(e.target.value);
    dom.tempValue.textContent = val.toFixed(2);
    sendCommand({ command: "set_temperature", value: val });
  });

  // Buttons
  dom.btnInject.addEventListener("click", () => {
    const label = prompt("Concept label:", "new_concept");
    if (label) {
      sendCommand({ command: "inject_concept", label });
    }
  });

  dom.btnPerturb.addEventListener("click", () => {
    sendCommand({ command: "inject_perturbation", magnitude: 1.0 });
  });

  dom.btnPause.addEventListener("click", () => {
    sendCommand({ command: paused ? "resume" : "pause" });
  });

  dom.btnReset.addEventListener("click", () => {
    if (confirm("Reset the simulation?")) {
      sendCommand({ command: "reset" });
    }
  });

  // Resize
  window.addEventListener("resize", () => resizeCanvases());
}

/* ────────────────────────────────────────────────────────────────────────────
   §15  INITIALIZATION
   ──────────────────────────────────────────────────────────────────────────── */
function init() {
  cacheDom();

  mainCanvas   = $("mainCanvas");
  mainCtx      = mainCanvas.getContext("2d");
  energyCanvas = $("energyCanvas");
  energyCtx    = energyCanvas.getContext("2d");

  resizeCanvases();
  setupEvents();
  connectWS();
  updatePhaseUI();

  requestAnimationFrame(animationLoop);
  console.log("[Ψ] Paradigm Ψ visualization initialized");
}

// Boot
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}

})();
