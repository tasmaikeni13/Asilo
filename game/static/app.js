(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const FILES = 8;
  const RANKS = 16;

  // Game & UI state
  let state = null;
  let selectedSq = null;
  let hoveredMove = null;
  let orientation = "horizontal"; // "horizontal" (16x8) or "vertical" (8x16)
  let flipped = false;

  // Engine / Eval bar state
  let analysisEnabled = true;
  let latestEval = null; // { whiteCp, bestMove, pv, depth, nodes, nps }
  let evalSeq = 0;
  let engineBusy = false;

  // Right-click drawing state (exact Lichess/openIron behavior)
  let userArrows = [];   // [{from, to, color}]
  let userCircles = [];  // [{sq, color}]
  let rDragFrom = null;

  // Left-click drag-and-drop state
  let lDragFrom = null;
  let lDragging = false;
  let lStartX = 0;
  let lStartY = 0;

  const SHORT_MODES = {
    standard: "Standard",
    classic_proper: "Proper only",
    honor: "Honor",
    de_corpore: "De Corpore (8)",
    de_bonis: "De Bonis (500)",
    de_lite: "De Lite (<=12d)",
    de_honore_liteque: "Honore Liteque",
  };

  const els = {
    boardCol: document.getElementById("board-col"),
    boardWrap: document.getElementById("board-wrap"),
    boardGrid: document.getElementById("board-grid"),
    arrowLayer: document.getElementById("arrow-layer"),
    dragGhost: document.getElementById("drag-ghost"),
    topDot: document.getElementById("top-dot"),
    topName: document.getElementById("top-name"),
    topCaps: document.getElementById("top-caps"),
    topGoods: document.getElementById("top-goods"),
    topDiff: document.getElementById("top-diff"),
    topTurn: document.getElementById("top-turn"),
    botDot: document.getElementById("bot-dot"),
    botName: document.getElementById("bot-name"),
    botCaps: document.getElementById("bot-caps"),
    botGoods: document.getElementById("bot-goods"),
    botDiff: document.getElementById("bot-diff"),
    botTurn: document.getElementById("bot-turn"),
    evalBar: document.getElementById("eval-bar"),
    evalFill: document.getElementById("eval-fill"),
    evalLabelTop: document.getElementById("eval-label-top"),
    evalLabelBot: document.getElementById("eval-label-bot"),
    engSwitch: document.getElementById("eng-switch"),
    scoreBox: document.getElementById("score-box"),
    engSub: document.getElementById("eng-sub"),
    pvMoves: document.getElementById("pv-moves"),
    evalGraph: document.getElementById("eval-graph"),
    evalGraphWrap: document.getElementById("eval-graph-wrap"),
    statusBar: document.getElementById("status-bar"),
    statusText: document.getElementById("status-text"),
    formulaBar: document.getElementById("formula-bar"),
    pyrStrip: document.getElementById("pyr-strip"),
    capStrip: document.getElementById("cap-strip"),
    movesScroll: document.getElementById("moves-scroll"),
    movesGrid: document.getElementById("moves-grid"),
    btnFirst: document.getElementById("btn-first"),
    btnPrev: document.getElementById("btn-prev"),
    btnNext: document.getElementById("btn-next"),
    btnLast: document.getElementById("btn-last"),
    btnFlip: document.getElementById("btn-flip"),
    btnOrient: document.getElementById("btn-orient"),
    btnRules: document.getElementById("btn-rules"),
    btnRfn: document.getElementById("btn-rfn"),
    btnNew: document.getElementById("btn-new"),
    rfnModal: document.getElementById("rfn-modal"),
    rfnInput: document.getElementById("rfn-input"),
    rgnInput: document.getElementById("rgn-input"),
    rfnErr: document.getElementById("rfn-err"),
    btnCopyRfn: document.getElementById("btn-copy-rfn"),
    btnCopyRgn: document.getElementById("btn-copy-rgn"),
    btnLoadRfn: document.getElementById("btn-load-rfn"),
    btnLoadRgn: document.getElementById("btn-load-rgn"),
    closeRfn: document.getElementById("close-rfn"),
    gearBtn: document.getElementById("gear-btn"),
    popover: document.getElementById("settings-popover"),
    optPreset: document.getElementById("opt-preset"),
    optMode: document.getElementById("opt-mode"),
    optPlayEng: document.getElementById("opt-play-eng"),
    optDepth: document.getElementById("opt-depth"),
    optEngMs: document.getElementById("opt-eng-ms"),
    optShowArrow: document.getElementById("opt-show-arrow"),
    optShowDots: document.getElementById("opt-show-dots"),
    optClearDraw: document.getElementById("opt-clear-draw"),
    rulesModal: document.getElementById("rules-modal"),
    closeRules: document.getElementById("close-rules"),
  };

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    return el;
  }

  async function apiGet(url) {
    const r = await fetch(url);
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "Request failed");
    return d;
  }

  async function apiPost(url, body = {}) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "Request failed");
    return d;
  }

  function sqParse(name) {
    return { f: name.charCodeAt(0) - 97, r: parseInt(name.slice(1), 10) - 1 };
  }

  function sqName(f, r) {
    return `${String.fromCharCode(97 + f)}${r + 1}`;
  }

  function gridDims() {
    return orientation === "horizontal" ? { cols: 16, rows: 8 } : { cols: 8, rows: 16 };
  }

  function computeSqSize() {
    const { cols, rows } = gridDims();
    const sideW = window.innerWidth <= 920 ? 270 : 320;
    const availW = Math.max(260, window.innerWidth - sideW - 22 - 48);
    const availH = Math.max(260, window.innerHeight - 102);
    const sq = Math.max(24, Math.min(72, Math.floor(Math.min(availW / cols, availH / rows))));
    document.documentElement.style.setProperty("--sq", `${sq}px`);
    document.documentElement.style.setProperty("--cols", String(cols));
    document.documentElement.style.setProperty("--rows", String(rows));
    return sq;
  }

  function sqToCell(f, r) {
    if (orientation === "horizontal") {
      return flipped
        ? { col: RANKS - 1 - r, row: f }
        : { col: r, row: FILES - 1 - f };
    }
    return flipped
      ? { col: FILES - 1 - f, row: r }
      : { col: f, row: RANKS - 1 - r };
  }

  function cellToSq(col, row) {
    if (orientation === "horizontal") {
      const f = flipped ? row : FILES - 1 - row;
      const r = flipped ? RANKS - 1 - col : col;
      return sqName(f, r);
    }
    const f = flipped ? FILES - 1 - col : col;
    const r = flipped ? row : RANKS - 1 - row;
    return sqName(f, r);
  }

  function arrowColorFromEvent(ev) {
    if (ev.shiftKey) return "rgba(210, 62, 52, 0.80)";
    if (ev.ctrlKey || ev.metaKey) return "rgba(54, 146, 231, 0.80)";
    if (ev.altKey) return "rgba(216, 122, 36, 0.82)";
    return "rgba(21, 120, 27, 0.78)";
  }

  function formatEvalText(whiteCp) {
    if (whiteCp == null) return "0.0";
    if (Math.abs(whiteCp) >= 29700) {
      const plies = Math.max(1, 30000 - Math.abs(whiteCp));
      return whiteCp > 0 ? `#${plies}` : `-#${plies}`;
    }
    const v = whiteCp / 100.0;
    if (Math.abs(v) < 0.05) return "0.0";
    return v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1);
  }

  function evalWhitePct(whiteCp) {
    if (whiteCp == null) return 50;
    if (whiteCp >= 29700) return 100;
    if (whiteCp <= -29700) return 0;
    // Calibrated to Asilo NNUE eval_scale_k=800 (sigmoid(cp/800) == 0.5 + 0.5*tanh(cp/1600))
    return Math.max(2, Math.min(98, 50 + 50 * Math.tanh(whiteCp / 1600)));
  }

  function pieceMap() {
    const m = new Map();
    if (state) for (const p of state.pieces) m.set(p.sq, p);
    return m;
  }

  function movesFromSelected() {
    if (!selectedSq || !state) return [];
    return state.legalMoves.filter(
      (m) => ((m.action === "MOVE" || m.action === "FLY") && m.fromSq === selectedSq)
          || (m.action === "CAPTURE" && m.fromSq === selectedSq)
    );
  }

  function findBoardMove(fromSq, toSq) {
    if (!state || !fromSq || !toSq) return null;
    // Normal or flying move to empty square
    const norm = state.legalMoves.find(
      (m) => (m.action === "MOVE" || m.action === "FLY") && m.fromSq === fromSq && m.toSq === toSq
    );
    if (norm) return norm;
    // Stationary capture initiated from fromSq against enemy on toSq (highest-value match if Pyramid)
    const caps = state.legalMoves.filter(
      (m) => m.action === "CAPTURE" && m.fromSq === fromSq && m.toSq === toSq
    );
    if (!caps.length) return null;
    caps.sort((a, b) => ((b.effects[0]?.removedValue || 0) - (a.effects[0]?.removedValue || 0)));
    return caps[0];
  }

  function stationaryCaps() {
    if (!state) return [];
    return state.legalMoves.filter((m) => m.action === "CAPTURE");
  }

  function buildPieceNode(p, sqPx) {
    const wrap = document.createElement("div");
    wrap.className = "piece-node";
    const img = document.createElement("img");
    const c = p.color === "white" ? "w" : "b";
    img.src = `/pieces/${c}${p.shape}.svg`;
    img.alt = p.label;
    img.draggable = false;
    wrap.appendChild(img);

    const val = document.createElement("span");
    val.className = `piece-val ${c} shape-${p.shape}`;
    const txt = String(p.value);
    const scale = txt.length >= 3
      ? (p.shape === "T" ? 0.19 : 0.21)
      : (txt.length === 2 ? 0.28 : 0.32);
    val.style.fontSize = `${Math.max(8, Math.round(sqPx * scale))}px`;
    val.textContent = txt;
    wrap.appendChild(val);

    if (p.shape === "P" && p.layers) {
      const pip = document.createElement("span");
      pip.className = "pyr-pip";
      pip.textContent = String(p.layers.filter((l) => l.intact).length);
      wrap.appendChild(pip);
    }
    return wrap;
  }

  function renderPlayerStrips() {
    const topIsBlack = !flipped;
    const w = state.captured.white;
    const b = state.captured.black;
    const diff = w.value - b.value;
    const modeInfo = state.victoryModeInfo || {};
    const bTgt = modeInfo.bodies || (modeInfo.honor ? modeInfo.honor[0] : null);
    const gTgt = modeInfo.goods || (modeInfo.honor ? modeInfo.honor[1] : null);

    function setStrip(isBlack, dot, name, caps, goods, diffEl, turnEl) {
      const side = isBlack ? "black" : "white";
      const data = isBlack ? b : w;
      dot.className = `side-dot ${isBlack ? "b" : "w"}`;
      name.textContent = isBlack ? "Black (Odds)" : "White (Evens)";
      caps.textContent = bTgt ? `${data.bodies}/${bTgt}` : `${data.bodies}b`;
      goods.textContent = gTgt ? `${data.value}/${gTgt}` : `${data.value}`;
      const myDiff = isBlack ? -diff : diff;
      diffEl.textContent = myDiff > 0 ? `+${myDiff}` : "";
      const active = state.outcome.status === "ongoing" && state.sideToMove === side;
      turnEl.textContent = active ? "To move" : "";
      turnEl.className = `turn-pill${active ? " active" : ""}`;
    }

    setStrip(topIsBlack, els.topDot, els.topName, els.topCaps, els.topGoods, els.topDiff, els.topTurn);
    setStrip(!topIsBlack, els.botDot, els.botName, els.botCaps, els.botGoods, els.botDiff, els.botTurn);
  }

  function renderBoard() {
    const sqPx = computeSqSize();
    const { cols, rows } = gridDims();
    const pmap = pieceMap();
    const selMoves = movesFromSelected();
    const targets = new Map();
    for (const mv of selMoves) targets.set(mv.toSq, mv);

    const last = state.history.length ? state.history[state.history.length - 1].move : null;
    const winSet = new Set(state.outcome.winningSquares || []);

    els.boardGrid.innerHTML = "";

    for (let row = 0; row < rows; row++) {
      for (let col = 0; col < cols; col++) {
        const name = cellToSq(col, row);
        const { f, r } = sqParse(name);
        const isLight = (f + r) % 2 === 1;
        const cell = document.createElement("div");
        cell.className = `sq ${isLight ? "light" : "dark"}`;
        cell.dataset.sq = name;

        if (last && (last.fromSq === name || last.toSq === name)) cell.classList.add("last");
        if (selectedSq === name) cell.classList.add("selected");
        if (winSet.has(name)) cell.classList.add("win-sq");

        // Embedded corner coordinates
        if (col === cols - 1) {
          const cf = document.createElement("span");
          cf.className = "coord-rank";
          cf.textContent = orientation === "horizontal" ? String.fromCharCode(97 + f) : String(r + 1);
          cell.appendChild(cf);
        }
        if (row === rows - 1) {
          const cr = document.createElement("span");
          cr.className = "coord-file";
          cr.textContent = orientation === "horizontal" ? String(r + 1) : String.fromCharCode(97 + f);
          cell.appendChild(cr);
        }

        const p = pmap.get(name);
        if (p) {
          const node = buildPieceNode(p, sqPx);
          if (lDragging && lDragFrom === name) node.classList.add("dragging");
          cell.appendChild(node);
        }

        const mv = targets.get(name);
        if (mv && els.optShowDots.checked) {
          const hasCap = (mv.action === "CAPTURE") || (mv.effects && mv.effects.length > 0);
          if (hasCap) {
            const ring = document.createElement("div");
            ring.className = "legal-cap";
            cell.appendChild(ring);
          } else {
            const dot = document.createElement("div");
            dot.className = `legal-dot${mv.action === "FLY" ? " fly" : ""}`;
            cell.appendChild(dot);
          }
        }

        // Hover formula preview for capture targets
        cell.addEventListener("mouseenter", () => {
          if (mv && mv.effects && mv.effects.length) {
            hoveredMove = mv;
            els.formulaBar.textContent = mv.effects.map((e) => e.explanation).join("  |  ");
            els.formulaBar.classList.add("show");
            renderArrows();
          } else if (hoveredMove) {
            hoveredMove = null;
            els.formulaBar.classList.remove("show");
            renderArrows();
          }
        });

        els.boardGrid.appendChild(cell);
      }
    }

    renderArrows();
  }

  function parseBestMoveSquares(bm) {
    if (!bm || bm === "none") return null;
    // Normal / Flying: "c4-d5", "c4-d5xd6,c9", "a3~b5"
    let m = bm.match(/^([a-h]\d+)[-~]([a-h]\d+)/);
    if (m) return { from: m[1], to: m[2] };
    // Stationary capture: "xc4@d8:A", "xc4+e6@d5:B"
    m = bm.match(/^x([a-h]\d+)(?:\+[a-h]\d+)?@([a-h]\d+)/);
    if (m) return { from: m[1], to: m[2] };
    return null;
  }

  function drawArrow(svg, fromSq, toSq, color, sqPx, widthFrac = 0.22) {
    const pf = sqParse(fromSq);
    const pt = sqParse(toSq);
    const cf = sqToCell(pf.f, pf.r);
    const ct = sqToCell(pt.f, pt.r);
    const x1 = (cf.col + 0.5) * sqPx;
    const y1 = (cf.row + 0.5) * sqPx;
    const x2 = (ct.col + 0.5) * sqPx;
    const y2 = (ct.row + 0.5) * sqPx;
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    if (len < 1) return;
    const ux = dx / len;
    const uy = dy / len;
    const headLen = sqPx * 0.42;
    const headW = sqPx * 0.34;
    const shaftW = sqPx * widthFrac;
    const sx = x1 + ux * (sqPx * 0.14);
    const sy = y1 + uy * (sqPx * 0.14);
    const bx = x2 - ux * headLen;
    const by = y2 - uy * headLen;
    const nx = -uy;
    const ny = ux;

    const pts = [
      `${sx + nx * shaftW / 2},${sy + ny * shaftW / 2}`,
      `${bx + nx * shaftW / 2},${by + ny * shaftW / 2}`,
      `${bx + nx * headW / 2},${by + ny * headW / 2}`,
      `${x2},${y2}`,
      `${bx - nx * headW / 2},${by - ny * headW / 2}`,
      `${bx - nx * shaftW / 2},${by - ny * shaftW / 2}`,
      `${sx - nx * shaftW / 2},${sy - ny * shaftW / 2}`,
    ].join(" ");
    svg.appendChild(svgEl("polygon", { points: pts, fill: color }));
  }

  function renderArrows() {
    const sqPx = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--sq")) || 48;
    const { cols, rows } = gridDims();
    const w = cols * sqPx;
    const h = rows * sqPx;
    const svg = els.arrowLayer;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("width", String(w));
    svg.setAttribute("height", String(h));
    svg.innerHTML = "";

    // 1. Winning Proper Progression line
    const winSqs = state && state.outcome.winningSquares;
    if (winSqs && winSqs.length >= 3) {
      const pts = winSqs.map((s) => {
        const p = sqParse(s);
        const c = sqToCell(p.f, p.r);
        return { x: (c.col + 0.5) * sqPx, y: (c.row + 0.5) * sqPx };
      }).sort((a, b) => (a.x !== b.x ? a.x - b.x : a.y - b.y));
      svg.appendChild(svgEl("line", {
        x1: pts[0].x, y1: pts[0].y, x2: pts[pts.length - 1].x, y2: pts[pts.length - 1].y,
        stroke: "#3692e7", "stroke-width": 4, "stroke-dasharray": "7 5",
      }));
    }

    // 2. Engine best-move arrow (subtle translucent slate-blue)
    if (analysisEnabled && els.optShowArrow.checked && latestEval && latestEval.bestMove && state.outcome.status === "ongoing") {
      const bm = parseBestMoveSquares(latestEval.bestMove);
      if (bm) drawArrow(svg, bm.from, bm.to, "rgba(74, 114, 152, 0.48)", sqPx, 0.18);
    }

    // 3. User right-click circles
    for (const c of userCircles) {
      const p = sqParse(c.sq);
      const cell = sqToCell(p.f, p.r);
      svg.appendChild(svgEl("circle", {
        cx: (cell.col + 0.5) * sqPx, cy: (cell.row + 0.5) * sqPx,
        r: sqPx * 0.44, fill: "none", stroke: c.color, "stroke-width": Math.max(2.5, sqPx * 0.08),
      }));
    }

    // 4. User right-click arrows
    for (const a of userArrows) drawArrow(svg, a.from, a.to, a.color, sqPx, 0.17);

    // 5. Capture hover dashed arithmetic sightlines
    if (hoveredMove && hoveredMove.effects && hoveredMove.effects.length) {
      for (const eff of hoveredMove.effects) {
        const tp = sqParse(eff.targetSq);
        const tc = sqToCell(tp.f, tp.r);
        const tx = (tc.col + 0.5) * sqPx;
        const ty = (tc.row + 0.5) * sqPx;
        svg.appendChild(svgEl("circle", {
          cx: tx, cy: ty, r: sqPx * 0.45,
          fill: "rgba(184, 55, 55, 0.24)", stroke: "#d94e4e", "stroke-width": 2.6,
        }));
        if (eff.attackerSq) {
          const ap = sqParse(eff.attackerSq);
          const ac = sqToCell(ap.f, ap.r);
          svg.appendChild(svgEl("line", {
            x1: (ac.col + 0.5) * sqPx, y1: (ac.row + 0.5) * sqPx, x2: tx, y2: ty,
            stroke: "#f0c975", "stroke-width": 3, "stroke-dasharray": "6 4",
          }));
        }
        if (eff.attacker2Sq) {
          const a2 = sqParse(eff.attacker2Sq);
          const c2 = sqToCell(a2.f, a2.r);
          svg.appendChild(svgEl("line", {
            x1: (c2.col + 0.5) * sqPx, y1: (c2.row + 0.5) * sqPx, x2: tx, y2: ty,
            stroke: "#72d69b", "stroke-width": 3, "stroke-dasharray": "6 4",
          }));
        }
      }
    }
  }

  function renderEvalBar() {
    els.evalBar.classList.toggle("hidden", !analysisEnabled);
    els.evalBar.classList.toggle("flipped", flipped);
    const wcp = latestEval ? latestEval.whiteCp : 0;
    const pct = evalWhitePct(wcp);
    els.evalFill.style.height = `${pct}%`;
    const txt = formatEvalText(wcp);
    if (wcp >= 0) {
      els.evalLabelBot.textContent = txt;
      els.evalLabelTop.textContent = "";
    } else {
      els.evalLabelTop.textContent = txt;
      els.evalLabelBot.textContent = "";
    }
    els.scoreBox.textContent = analysisEnabled ? txt : "--";
  }

  function renderEvalGraph() {
    const svg = els.evalGraph;
    svg.innerHTML = "";
    const hist = state.evalHistory || [];
    const midY = 22;
    svg.appendChild(svgEl("line", {
      x1: 0, y1: midY, x2: 320, y2: midY, stroke: "#d87a24", "stroke-width": 0.9, opacity: 0.7,
    }));
    if (hist.length < 2) return;
    const maxPly = Math.max(hist.length - 1, 1);
    let pathD = `M 0,${midY}`;
    let lineD = "";
    for (let i = 0; i < hist.length; i++) {
      const x = (i / maxPly) * 320;
      const pct = evalWhitePct(hist[i].whiteCp) / 100; // 0..1
      const y = (1 - pct) * 40 + 2;
      pathD += ` L ${x.toFixed(1)},${y.toFixed(1)}`;
      lineD += (i === 0 ? "M " : " L ") + `${x.toFixed(1)},${y.toFixed(1)}`;
    }
    pathD += ` L 320,${midY} Z`;
    svg.appendChild(svgEl("path", { d: pathD, fill: "rgba(236, 232, 222, 0.20)" }));
    svg.appendChild(svgEl("path", { d: lineD, fill: "none", stroke: "#ececec", "stroke-width": 1.4 }));
    // Current ply cursor
    const cx = Math.min(320, (state.ply / maxPly) * 320);
    svg.appendChild(svgEl("line", {
      x1: cx, y1: 0, x2: cx, y2: 44, stroke: "#3692e7", "stroke-width": 1.2,
    }));
  }

  function renderConditionalStrips() {
    // Pyramid layer chip strip (shown only when a Pyramid is selected)
    const p = selectedSq ? pieceMap().get(selectedSq) : null;
    if (p && p.shape === "P" && p.layers) {
      els.pyrStrip.innerHTML = "";
      for (const l of p.layers.slice().reverse()) {
        const chip = document.createElement("span");
        chip.className = `pyr-chip${l.intact ? "" : " gone"}`;
        chip.textContent = `${l.shape}${l.value}`;
        els.pyrStrip.appendChild(chip);
      }
      els.pyrStrip.classList.add("show");
    } else {
      els.pyrStrip.classList.remove("show");
    }

    // Stationary captures quick-actions (shown only when available)
    const caps = stationaryCaps();
    if (caps.length) {
      els.capStrip.innerHTML = "";
      for (const mv of caps) {
        const eff = mv.effects[0];
        const btn = document.createElement("button");
        btn.className = "cap-btn";
        btn.innerHTML = `<span><span class="cap-kind">${mv.capKindName}:</span> ${eff ? eff.explanation.replace(/^[^:]+:\s*/, "") : ""}</span><span>${mv.notation}</span>`;
        btn.addEventListener("mouseenter", () => {
          hoveredMove = mv;
          renderArrows();
        });
        btn.addEventListener("mouseleave", () => {
          hoveredMove = null;
          renderArrows();
        });
        btn.addEventListener("click", () => executeMove(mv.notation));
        els.capStrip.appendChild(btn);
      }
      els.capStrip.classList.add("show");
    } else {
      els.capStrip.classList.remove("show");
    }
  }

  function renderMoves() {
    els.movesGrid.innerHTML = "";
    const hist = state.history || [];
    for (let i = 0; i < hist.length; i += 2) {
      const w = hist[i];
      const b = hist[i + 1];
      const num = document.createElement("div");
      num.className = "mv-num";
      num.textContent = String(Math.floor(i / 2) + 1);
      els.movesGrid.appendChild(num);

      const wc = document.createElement("div");
      wc.className = `mv-cell${w.move.effects && w.move.effects.length ? " cap" : ""}${state.ply === i + 1 ? " active" : ""}`;
      wc.textContent = w.move.notation;
      wc.title = w.move.notation;
      wc.addEventListener("click", () => jumpToPly(i + 1));
      els.movesGrid.appendChild(wc);

      const bc = document.createElement("div");
      if (b) {
        bc.className = `mv-cell${b.move.effects && b.move.effects.length ? " cap" : ""}${state.ply === i + 2 ? " active" : ""}`;
        bc.textContent = b.move.notation;
        bc.title = b.move.notation;
        bc.addEventListener("click", () => jumpToPly(i + 2));
      } else {
        bc.className = "mv-cell";
      }
      els.movesGrid.appendChild(bc);
    }
    els.movesScroll.scrollTop = els.movesScroll.scrollHeight;
  }

  function populateDropdowns() {
    if (!els.optPreset.options.length && state.presets) {
      for (const p of state.presets) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.label;
        els.optPreset.appendChild(opt);
      }
    }
    els.optPreset.value = state.presetId || "standard";

    if (!els.optMode.options.length && state.victoryModes) {
      for (const [k, label] of Object.entries(state.victoryModes)) {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = SHORT_MODES[k] || label;
        opt.title = label;
        els.optMode.appendChild(opt);
      }
    }
    els.optMode.value = state.victoryMode;
  }

  function renderAll() {
    populateDropdowns();
    renderPlayerStrips();
    renderBoard();
    renderEvalBar();
    renderEvalGraph();
    renderConditionalStrips();
    renderMoves();

    els.btnPrev.disabled = !state.canUndo;
    els.btnFirst.disabled = !state.canUndo;
    els.btnNext.disabled = !state.canRedo;
    els.btnLast.disabled = !state.canRedo;
    els.btnOrient.textContent = orientation === "horizontal" ? "8×16" : "16×8";
    els.engSwitch.classList.toggle("on", analysisEnabled);
    els.engSwitch.setAttribute("aria-checked", String(analysisEnabled));

    if (state.outcome.status !== "ongoing") {
      els.statusBar.className = `status-bar show${state.outcome.status === "win" ? " win" : ""}`;
      const who = state.outcome.status === "win"
        ? `${state.outcome.winner === "white" ? "White" : "Black"} wins — `
        : "";
      const vals = state.outcome.winningValues && state.outcome.winningValues.length
        ? ` [${state.outcome.winningValues.join(", ")}]`
        : "";
      els.statusText.textContent = `${who}${state.outcome.reason}${vals}`;
    } else {
      els.statusBar.className = "status-bar";
    }
  }

  async function requestEval() {
    if (!analysisEnabled || !state) {
      els.engSub.textContent = "Analysis paused";
      els.pvMoves.textContent = "";
      return;
    }
    if (!state.engineAvailable) {
      els.engSub.textContent = "Engine binary missing";
      return;
    }
    if (!state.engineCompatible) {
      els.engSub.textContent = "Eval uses Standard opening";
      els.pvMoves.textContent = "";
      return;
    }
    const mySeq = ++evalSeq;
    els.engSub.textContent = "Analyzing...";
    const depth = Math.max(2, Math.min(8, parseInt(els.optDepth.value, 10) || 5));
    try {
      const res = await apiPost("/api/eval", { depth });
      if (mySeq !== evalSeq) return;
      if (!res.available) {
        els.engSub.textContent = res.reason || "Unavailable";
        return;
      }
      latestEval = res;
      if (res.evalHistory) state.evalHistory = res.evalHistory;
      const knps = res.nps ? `${(res.nps / 1000).toFixed(0)}k nps` : "";
      els.engSub.textContent = `d${res.depth}  ${res.nodes.toLocaleString()} nodes  ${knps}`;
      els.pvMoves.textContent = (res.pv || []).slice(0, 8).join(" ");
      renderEvalBar();
      renderEvalGraph();
      renderArrows();
    } catch {
      if (mySeq === evalSeq) els.engSub.textContent = "Eval error";
    }
  }

  async function maybePlayEngineMove() {
    const mode = els.optPlayEng.value;
    if (mode === "off" || engineBusy || !state || state.outcome.status !== "ongoing") return;
    if (!state.engineCompatible || state.sideToMove !== mode) return;
    engineBusy = true;
    els.engSub.textContent = "Engine thinking...";
    try {
      const ms = Math.max(60, Math.min(3000, parseInt(els.optEngMs.value, 10) || 240));
      state = await apiPost("/api/engine_move", { movetime: ms });
      if (state.lastEval) latestEval = state.lastEval;
      selectedSq = null;
      hoveredMove = null;
      userArrows = [];
      userCircles = [];
      renderAll();
      requestEval();
    } finally {
      engineBusy = false;
    }
  }

  async function executeMove(notation) {
    selectedSq = null;
    hoveredMove = null;
    userArrows = [];
    userCircles = [];
    els.formulaBar.classList.remove("show");
    state = await apiPost("/api/move", { notation });
    renderAll();
    if (els.optPlayEng.value !== "off" && state.engineCompatible && state.sideToMove === els.optPlayEng.value) {
      await maybePlayEngineMove();
    } else {
      requestEval();
    }
  }

  async function jumpToPly(ply) {
    selectedSq = null;
    hoveredMove = null;
    userArrows = [];
    userCircles = [];
    state = await apiPost("/api/jump", { ply });
    renderAll();
    requestEval();
  }

  // Board mouse interactions (left click/drag to move + right click arrows/circles)
  function sqFromEvent(ev) {
    const rect = els.boardGrid.getBoundingClientRect();
    const { cols, rows } = gridDims();
    const col = Math.floor(((ev.clientX - rect.left) / rect.width) * cols);
    const row = Math.floor(((ev.clientY - rect.top) / rect.height) * rows);
    if (col < 0 || col >= cols || row < 0 || row >= rows) return null;
    return cellToSq(col, row);
  }

  els.boardWrap.addEventListener("contextmenu", (ev) => ev.preventDefault());

  els.boardWrap.addEventListener("mousedown", (ev) => {
    const sq = sqFromEvent(ev);
    if (!sq || !state) return;

    if (ev.button === 2) {
      rDragFrom = sq;
      return;
    }
    if (ev.button !== 0) return;

    // Clear user right-click marks on left-click
    if (userArrows.length || userCircles.length) {
      userArrows = [];
      userCircles = [];
    }

    // If clicking a legal move or stationary-capture destination for current selection, execute it
    if (selectedSq) {
      const mv = findBoardMove(selectedSq, sq);
      if (mv) {
        executeMove(mv.notation);
        return;
      }
    }

    const p = pieceMap().get(sq);
    if (p) {
      selectedSq = p.sq;
      if (p.color === state.sideToMove && state.outcome.status === "ongoing") {
        lDragFrom = sq;
        lStartX = ev.clientX;
        lStartY = ev.clientY;
        lDragging = false;
      }
      renderAll();
    } else {
      selectedSq = null;
      renderAll();
    }
  });

  window.addEventListener("mousemove", (ev) => {
    if (!lDragFrom) return;
    if (!lDragging && Math.hypot(ev.clientX - lStartX, ev.clientY - lStartY) > 6) {
      const p = pieceMap().get(lDragFrom);
      if (p) {
        lDragging = true;
        const sqPx = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--sq")) || 52;
        els.dragGhost.innerHTML = "";
        els.dragGhost.style.width = `${sqPx}px`;
        els.dragGhost.style.height = `${sqPx}px`;
        els.dragGhost.style.display = "flex";
        els.dragGhost.style.alignItems = "center";
        els.dragGhost.style.justifyContent = "center";
        els.dragGhost.appendChild(buildPieceNode(p, sqPx));
        renderBoard();
      }
    }
    if (lDragging) {
      els.dragGhost.style.left = `${ev.clientX}px`;
      els.dragGhost.style.top = `${ev.clientY}px`;
    }
  });

  window.addEventListener("mouseup", (ev) => {
    if (ev.button === 2 && rDragFrom) {
      const sq = sqFromEvent(ev);
      const color = arrowColorFromEvent(ev);
      if (sq && sq === rDragFrom) {
        const idx = userCircles.findIndex((c) => c.sq === sq && c.color === color);
        if (idx >= 0) userCircles.splice(idx, 1);
        else userCircles.push({ sq, color });
      } else if (sq && sq !== rDragFrom) {
        const idx = userArrows.findIndex((a) => a.from === rDragFrom && a.to === sq && a.color === color);
        if (idx >= 0) userArrows.splice(idx, 1);
        else userArrows.push({ from: rDragFrom, to: sq, color });
      }
      rDragFrom = null;
      renderArrows();
      return;
    }

    if (lDragFrom) {
      const from = lDragFrom;
      const wasDrag = lDragging;
      lDragFrom = null;
      lDragging = false;
      els.dragGhost.style.display = "none";
      if (wasDrag) {
        const to = sqFromEvent(ev);
        if (to && to !== from) {
          const mv = findBoardMove(from, to);
          if (mv) {
            executeMove(mv.notation);
            return;
          }
        }
        renderBoard();
      }
    }
  });

  // Controls
  els.engSwitch.addEventListener("click", () => {
    analysisEnabled = !analysisEnabled;
    renderAll();
    requestEval();
  });

  els.gearBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    els.popover.classList.toggle("open");
    els.gearBtn.classList.toggle("active", els.popover.classList.contains("open"));
  });
  document.addEventListener("click", (ev) => {
    if (!els.popover.contains(ev.target) && ev.target !== els.gearBtn) {
      els.popover.classList.remove("open");
      els.gearBtn.classList.remove("active");
    }
  });

  els.btnFirst.addEventListener("click", () => jumpToPly(0));
  els.btnPrev.addEventListener("click", () => jumpToPly(Math.max(0, state.ply - 1)));
  els.btnNext.addEventListener("click", () => jumpToPly(state.ply + 1));
  els.btnLast.addEventListener("click", () => {
    let maxP = state.ply;
    // Fast-forward cleanly by sending a large target ply
    jumpToPly(9999);
    void maxP;
  });

  els.btnFlip.addEventListener("click", () => {
    flipped = !flipped;
    renderAll();
  });

  els.btnOrient.addEventListener("click", () => {
    orientation = orientation === "horizontal" ? "vertical" : "horizontal";
    renderAll();
  });

  els.btnNew.addEventListener("click", async () => {
    selectedSq = null;
    hoveredMove = null;
    userArrows = [];
    userCircles = [];
    latestEval = null;
    state = await apiPost("/api/new", {
      presetId: els.optPreset.value,
      victoryMode: els.optMode.value,
    });
    renderAll();
    if (els.optPlayEng.value === "white") await maybePlayEngineMove();
    else requestEval();
  });

  els.optPreset.addEventListener("change", async () => {
    selectedSq = null;
    userArrows = [];
    userCircles = [];
    latestEval = null;
    state = await apiPost("/api/new", {
      presetId: els.optPreset.value,
      victoryMode: els.optMode.value,
    });
    renderAll();
    requestEval();
  });

  els.optMode.addEventListener("change", async () => {
    latestEval = null;
    state = await apiPost("/api/mode", { victoryMode: els.optMode.value });
    renderAll();
    requestEval();
  });

  els.optPlayEng.addEventListener("change", () => maybePlayEngineMove());
  els.optDepth.addEventListener("change", () => requestEval());
  els.optShowArrow.addEventListener("change", () => renderArrows());
  els.optShowDots.addEventListener("change", () => renderBoard());
  els.optClearDraw.addEventListener("click", () => {
    userArrows = [];
    userCircles = [];
    renderArrows();
  });

  els.evalGraphWrap.addEventListener("click", (ev) => {
    const hist = state.evalHistory || [];
    if (hist.length < 2) return;
    const rect = els.evalGraphWrap.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
    jumpToPly(Math.round(frac * (hist.length - 1)));
  });

  els.btnRfn.addEventListener("click", () => {
    els.rfnInput.value = state.rfn || "";
    els.rgnInput.value = state.rgn || "";
    els.rfnErr.textContent = "";
    els.rfnModal.classList.add("open");
  });
  els.closeRfn.addEventListener("click", () => els.rfnModal.classList.remove("open"));
  els.rfnModal.addEventListener("click", (ev) => {
    if (ev.target === els.rfnModal) els.rfnModal.classList.remove("open");
  });
  els.btnCopyRfn.addEventListener("click", () => { navigator.clipboard?.writeText(els.rfnInput.value); els.rfnErr.textContent = "Copied RFN."; });
  els.btnCopyRgn.addEventListener("click", () => { navigator.clipboard?.writeText(els.rgnInput.value); els.rfnErr.textContent = "Copied RGN."; });
  els.btnLoadRfn.addEventListener("click", async () => {
    try {
      state = await apiPost("/api/load_rfn", { rfn: els.rfnInput.value });
      selectedSq = null; latestEval = null; userArrows = []; userCircles = [];
      els.rfnModal.classList.remove("open");
      renderAll(); requestEval();
    } catch (err) { els.rfnErr.textContent = err.message; }
  });
  els.btnLoadRgn.addEventListener("click", async () => {
    try {
      state = await apiPost("/api/load_rgn", { rgn: els.rgnInput.value });
      selectedSq = null; latestEval = null; userArrows = []; userCircles = [];
      els.rfnModal.classList.remove("open");
      renderAll(); requestEval();
    } catch (err) { els.rfnErr.textContent = err.message; }
  });

  els.btnRules.addEventListener("click", () => els.rulesModal.classList.add("open"));
  els.closeRules.addEventListener("click", () => els.rulesModal.classList.remove("open"));
  els.rulesModal.addEventListener("click", (ev) => {
    if (ev.target === els.rulesModal) els.rulesModal.classList.remove("open");
  });

  window.addEventListener("resize", () => {
    if (state) renderBoard();
  });

  (async function init() {
    state = await apiGet("/api/state");
    renderAll();
    requestEval();
  })();
})();
