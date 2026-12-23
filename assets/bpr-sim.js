/* DOM controller for the toy BPR-MF simulator on the lesson page. */
(function () {
  "use strict";

  var root = document.querySelector("[data-bpr-sim]");
  if (!root || !window.BPRCore) return;

  var core = window.BPRCore;
  var U = core.U;
  var I = core.I;

  var el = {
    seed: root.querySelector("#sim-seed"),
    epochs: root.querySelector("#sim-epochs"),
    batch: root.querySelector("#sim-batch"),
    lr: root.querySelector("#sim-lr"),
    reg: root.querySelector("#sim-reg"),
    status: root.querySelector("#sim-status"),
    step: root.querySelector("#sim-step"),
    play: root.querySelector("#sim-play"),
    finish: root.querySelector("#sim-finish"),
    reset: root.querySelector("#sim-reset"),
    emb: root.querySelector("#emb-svg"),
    loss: root.querySelector("#loss-svg"),
    batchReadout: root.querySelector("#batch-readout"),
    insU: root.querySelector("#ins-u"),
    insI: root.querySelector("#ins-i"),
    insJ: root.querySelector("#ins-j"),
    insReadout: root.querySelector("#ins-readout"),
    scoreBody: root.querySelector("#score-body"),
    out: {}
  };

  Array.prototype.forEach.call(root.querySelectorAll("[data-out]"), function (node) {
    el.out[node.getAttribute("data-out")] = node;
  });

  var sim = null;
  var playing = false;
  var rafId = null;
  var lastTick = 0;
  var tickMs = 150;

  function params() {
    return {
      dim: 2,
      seed: Number(el.seed.value) || 0,
      epochs: Number(el.epochs.value),
      batchSize: Number(el.batch.value),
      lr: Number(el.lr.value),
      reg: Number(el.reg.value)
    };
  }

  function syncOutputs() {
    el.out.epochs.textContent = el.epochs.value;
    el.out.batch.textContent = el.batch.value;
    el.out.lr.textContent = Number(el.lr.value).toFixed(2);
    el.out.reg.textContent = Number(el.reg.value).toFixed(3);
  }

  function fmt(x, digits) {
    if (!Number.isFinite(x)) return "—";
    var s = x.toFixed(digits === undefined ? 2 : digits);
    return x >= 0 ? "+" + s : s;
  }

  function option(value, text) {
    var opt = document.createElement("option");
    opt.value = String(value);
    opt.textContent = text;
    return opt;
  }

  function fillSelect(select, values, prefix) {
    select.innerHTML = "";
    values.forEach(function (v) {
      select.appendChild(option(v, prefix + v));
    });
  }

  function syncItemOptions() {
    var u = Number(el.insU.value);
    var prevI = Number(el.insI.value);
    var prevJ = Number(el.insJ.value);
    fillSelect(el.insI, core.POSITIVES[u], "i");
    fillSelect(el.insJ, core.NEGATIVES[u], "j");
    if (core.POSITIVES[u].indexOf(prevI) !== -1) el.insI.value = String(prevI);
    if (core.NEGATIVES[u].indexOf(prevJ) !== -1) el.insJ.value = String(prevJ);
  }

  function initInspector() {
    fillSelect(el.insU, Array.from({ length: U }, function (_, k) { return k; }), "u");
    el.insU.value = "0";
    syncItemOptions();
    if (core.NEGATIVES[0].length) el.insJ.value = String(core.NEGATIVES[0][0]);
  }

  function inspected() {
    return {
      u: Number(el.insU.value),
      i: Number(el.insI.value),
      j: Number(el.insJ.value)
    };
  }

  function stopPlaying() {
    playing = false;
    if (rafId !== null) window.cancelAnimationFrame(rafId);
    rafId = null;
    el.play.textContent = "Chạy chậm";
    el.play.setAttribute("aria-pressed", "false");
  }

  function create() {
    stopPlaying();
    sim = core.createSim(params());
    render();
  }

  function renderEmbedding(ins) {
    var E = sim.getEmbedding();
    var dim = sim.dim;
    var nodes = U + I;
    var maxAbs = 0.12;
    for (var n = 0; n < nodes; n += 1) {
      for (var d = 0; d < dim; d += 1) {
        var v = Math.abs(E[n * dim + d]);
        if (v > maxAbs) maxAbs = v;
      }
    }
    maxAbs = Math.ceil(maxAbs * 10) / 10;
    var W = 400;
    var H = 320;
    var cx = W / 2;
    var cy = H / 2;
    var half = 126;
    var scale = half / maxAbs;

    function px(node, axis) {
      var val = E[node * dim + axis];
      return axis === 0 ? cx + val * scale : cy - val * scale;
    }

    var out = [];
    out.push('<line class="axis-line" x1="' + (cx - half) + '" y1="' + cy + '" x2="' + (cx + half) + '" y2="' + cy + '"/>');
    out.push('<line class="axis-line" x1="' + cx + '" y1="' + (cy - half) + '" x2="' + cx + '" y2="' + (cy + half) + '"/>');
    [-0.5, 0.5].forEach(function (f) {
      var gx = cx + f * half * 2;
      var gy = cy - f * half * 2;
      out.push('<line class="grid-line" x1="' + gx + '" y1="' + (cy - half) + '" x2="' + gx + '" y2="' + (cy + half) + '"/>');
      out.push('<line class="grid-line" x1="' + (cx - half) + '" y1="' + gy + '" x2="' + (cx + half) + '" y2="' + gy + '"/>');
    });
    out.push('<text x="' + (cx + half) + '" y="14" text-anchor="end">+ ' + maxAbs.toFixed(1) + '</text>');

    var uNode = ins.u;
    var iNode = U + ins.i;
    var jNode = U + ins.j;
    out.push('<line class="pair-pos" x1="' + px(uNode, 0) + '" y1="' + px(uNode, 1) + '" x2="' + px(iNode, 0) + '" y2="' + px(iNode, 1) + '"/>');
    out.push('<line class="pair-neg" x1="' + px(uNode, 0) + '" y1="' + px(uNode, 1) + '" x2="' + px(jNode, 0) + '" y2="' + px(jNode, 1) + '"/>');

    for (var u = 0; u < U; u += 1) {
      var x = px(u, 0);
      var y = px(u, 1);
      out.push('<circle class="node-editor" cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="5.5"/>');
      out.push('<text class="node-label" x="' + (x + 8).toFixed(1) + '" y="' + (y - 7).toFixed(1) + '">u' + u + '</text>');
    }
    for (var i = 0; i < I; i += 1) {
      var inode = U + i;
      var ix = px(inode, 0);
      var iy = px(inode, 1);
      var cls = "node-item" + (i === ins.j ? " neg-target" : "");
      var size = 4.5;
      out.push('<rect class="' + cls + '" x="' + (ix - size).toFixed(1) + '" y="' + (iy - size).toFixed(1) + '" width="' + (size * 2) + '" height="' + (size * 2) + '"/>');
      out.push('<text class="node-label" x="' + (ix + 8).toFixed(1) + '" y="' + (iy - 7).toFixed(1) + '">i' + i + '</text>');
    }
    el.emb.innerHTML = out.join("");
  }

  function renderLossChart() {
    var hist = sim.getHistory();
    var W = 360;
    var H = 150;
    var left = 38;
    var right = 10;
    var top = 12;
    var bottom = 22;
    if (!hist.length) {
      el.loss.innerHTML = '<text x="' + (W / 2) + '" y="' + (H / 2) + '" text-anchor="middle">Chưa có batch nào</text>';
      return;
    }
    var maxLoss = 0.05;
    hist.forEach(function (h) { if (h.loss > maxLoss) maxLoss = h.loss; });
    maxLoss = Math.ceil(maxLoss * 10) / 10;
    var totalSteps = Math.max(1, sim.getProgress().epochs * sim.getProgress().batchesPerEpoch);
    var maxX = Math.max(totalSteps, hist.length);

    function xOf(step) { return left + ((step - 1) / Math.max(1, maxX - 1)) * (W - left - right); }
    function yOf(loss) { return top + (1 - loss / maxLoss) * (H - top - bottom); }

    var out = [];
    [0, 0.5, 1].forEach(function (f) {
      var y = top + (1 - f) * (H - top - bottom);
      out.push('<line class="plot-grid" x1="' + left + '" y1="' + y + '" x2="' + (W - right) + '" y2="' + y + '"/>');
      out.push('<text x="' + (left - 4) + '" y="' + (y + 3) + '" text-anchor="end">' + (maxLoss * f).toFixed(2) + '</text>');
    });
    var prevEpoch = null;
    hist.forEach(function (h) {
      if (prevEpoch !== null && h.epoch !== prevEpoch) {
        var x = xOf(h.step);
        out.push('<line class="epoch-tick" x1="' + x + '" y1="' + top + '" x2="' + x + '" y2="' + (H - bottom) + '"/>');
      }
      prevEpoch = h.epoch;
    });
    var points = hist.map(function (h) {
      return xOf(h.step).toFixed(1) + "," + yOf(h.loss).toFixed(1);
    }).join(" ");
    out.push('<polyline class="loss-line" points="' + points + '"/>');
    var last = hist[hist.length - 1];
    out.push('<circle class="loss-dot" cx="' + xOf(last.step).toFixed(1) + '" cy="' + yOf(last.loss).toFixed(1) + '" r="3"/>');
    out.push('<text x="' + left + '" y="' + (H - 6) + '">batch 1</text>');
    out.push('<text x="' + (W - right) + '" y="' + (H - 6) + '" text-anchor="end">batch ' + maxX + '</text>');
    el.loss.innerHTML = out.join("");
  }

  function renderInspector(ins) {
    var ev = sim.tripleEval(ins.u, ins.i, ins.j);
    el.insReadout.innerHTML =
      '<span class="k">cặp đang xem:</span> u' + ins.u + ' · i' + ins.i + ' · j' + ins.j + '<br>' +
      '<span class="k">f(u,i)</span> = <span class="v-pos">' + fmt(ev.posScore, 3) + '</span>' +
      ' &nbsp; <span class="k">f(u,j)</span> = <span class="v-neg">' + fmt(ev.negScore, 3) + '</span><br>' +
      '<span class="k">Δ = f(u,i) − f(u,j)</span> = ' + fmt(ev.delta, 3) + '<br>' +
      '<span class="k">log(1 + e<sup>−Δ</sup>)</span> = ' + ev.loss.toFixed(4);
  }

  function renderBatchReadout() {
    var last = sim.getLastBatch();
    if (!last) {
      el.batchReadout.textContent = "Chưa chạy batch nào. Bấm “Bước 1 batch” để xem loss và gradient cập nhật embedding.";
      return;
    }
    var parts = last.triples.map(function (t) {
      return "(u" + t.u + ", i" + t.i + ", j" + t.j + "): Δ = " + fmt(t.delta, 2);
    }).join("<br>");
    el.batchReadout.innerHTML =
      "Batch gần nhất — bước " + last.step + ", epoch " + last.epoch + ", b = " + last.triples.length + "<br>" +
      "loss = " + last.loss.toFixed(4) + " = rank " + last.rankLoss.toFixed(4) + " + L2 " + last.regLoss.toFixed(4) + "<br>" +
      "‖∇L(E)‖ = " + last.gradNorm.toFixed(4) + "<br>" + parts;
  }

  function renderScores(ins) {
    var scores = sim.allScores();
    var out = [];
    for (var u = 0; u < U; u += 1) {
      var cells = ['<th scope="row">u' + u + '</th>'];
      for (var i = 0; i < I; i += 1) {
        var cls = [];
        if (core.KNOWN[u][i]) cls.push("known");
        if (u === ins.u && i === ins.i) cls.push("inspected", "cell-pos");
        if (u === ins.u && i === ins.j) cls.push("inspected", "cell-neg");
        cells.push('<td class="' + cls.join(" ") + '">' + fmt(scores[u][i], 2) + "</td>");
      }
      out.push("<tr>" + cells.join("") + "</tr>");
    }
    el.scoreBody.innerHTML = out.join("");
  }

  function renderStatus() {
    var p = sim.getProgress();
    if (p.done) {
      el.status.textContent = "Đã xong · " + p.epochs + " epoch · " + p.step + " batch · dim=2";
    } else {
      el.status.textContent = "Epoch " + p.epoch + "/" + p.epochs + " · bước " + p.step + " · batch " + p.batchInEpoch + "/" + p.batchesPerEpoch;
    }
    el.step.disabled = p.done;
    el.finish.disabled = p.done;
    el.play.disabled = p.done;
    if (p.done) {
      el.play.textContent = "Đã xong";
      el.play.setAttribute("aria-pressed", "false");
    } else if (!playing) {
      el.play.textContent = "Chạy chậm";
      el.play.setAttribute("aria-pressed", "false");
    }
  }

  function render() {
    if (!sim) return;
    syncOutputs();
    var ins = inspected();
    renderEmbedding(ins);
    renderLossChart();
    renderInspector(ins);
    renderBatchReadout();
    renderScores(ins);
    renderStatus();
  }

  function stepOnce() {
    if (!sim) return;
    var before = sim.getProgress().step;
    sim.stepBatch();
    if (sim.getProgress().step === before) stopPlaying();
    render();
  }

  function tick(now) {
    if (!playing) return;
    if (now - lastTick >= tickMs) {
      lastTick = now;
      var result = sim.stepBatch();
      render();
      if (!result || sim.getProgress().done) {
        stopPlaying();
        renderStatus();
        return;
      }
    }
    rafId = window.requestAnimationFrame(tick);
  }

  function togglePlay() {
    if (sim.getProgress().done) return;
    if (playing) {
      stopPlaying();
      renderStatus();
      return;
    }
    playing = true;
    el.play.textContent = "Tạm dừng";
    el.play.setAttribute("aria-pressed", "true");
    lastTick = performance.now();
    rafId = window.requestAnimationFrame(tick);
  }

  // Bind controls.
  [el.epochs, el.batch, el.lr, el.reg].forEach(function (input) {
    input.addEventListener("input", function () {
      syncOutputs();
      create();
    });
  });
  el.seed.addEventListener("change", create);
  el.reset.addEventListener("click", create);
  el.step.addEventListener("click", function () {
    stopPlaying();
    stepOnce();
  });
  el.play.addEventListener("click", togglePlay);
  el.finish.addEventListener("click", function () {
    stopPlaying();
    var guard = 0;
    while (!sim.getProgress().done && guard < 10000) {
      sim.stepBatch();
      guard += 1;
    }
    render();
  });
  el.insU.addEventListener("change", function () {
    syncItemOptions();
    render();
  });
  el.insI.addEventListener("change", render);
  el.insJ.addEventListener("change", render);

  initInspector();
  create();
})();
