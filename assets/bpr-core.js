/* Pure toy-data simulation of the BPR-MF training loop in docs/spec.md.
 * No DOM dependencies; exposed as BPRCore for the lesson page and for tests.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.BPRCore = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var U = 4;
  var I = 6;

  // R edges in CSR row-major order (u, i).
  var EDGES = [
    [0, 0], [0, 1],
    [1, 1], [1, 2],
    [2, 0], [2, 3],
    [3, 2], [3, 3], [3, 4]
  ];

  // K includes R plus one pair known from train but dropped for missing text.
  var KNOWN_PAIRS = EDGES.concat([[0, 5]]);
  var KNOWN = [];
  for (var u0 = 0; u0 < U; u0 += 1) {
    KNOWN.push(new Array(I).fill(false));
  }
  KNOWN_PAIRS.forEach(function (pair) {
    KNOWN[pair[0]][pair[1]] = true;
  });

  var POSITIVES = [];
  var NEGATIVES = [];
  for (var u1 = 0; u1 < U; u1 += 1) {
    POSITIVES.push([]);
    NEGATIVES.push([]);
    for (var i1 = 0; i1 < I; i1 += 1) {
      if (KNOWN[u1][i1] && EDGES.some(function (e) { return e[0] === u1 && e[1] === i1; })) {
        POSITIVES[u1].push(i1);
      }
      if (!KNOWN[u1][i1]) NEGATIVES[u1].push(i1);
    }
  }

  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function normal(rng) {
    var u = 0;
    var v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function sigmoid(x) {
    if (x >= 0) {
      var z = Math.exp(-x);
      return 1 / (1 + z);
    }
    var z2 = Math.exp(x);
    return z2 / (1 + z2);
  }

  function log1pexp(x) {
    if (x > 0) return x + Math.log1p(Math.exp(-x));
    return Math.log1p(Math.exp(x));
  }

  function batchLossGrad(E, dim, edges, negs, reg) {
    var nodes = U + I;
    var b = edges.length;
    var grad = new Float32Array(nodes * dim);
    var rankSum = 0;
    var regSum = 0;
    var triples = [];

    for (var k = 0; k < b; k += 1) {
      var u = edges[k][0];
      var i = edges[k][1];
      var j = negs[k];
      var un = u;
      var inode = U + i;
      var jnode = U + j;

      var delta = 0;
      for (var d = 0; d < dim; d += 1) {
        delta += E[un * dim + d] * (E[inode * dim + d] - E[jnode * dim + d]);
      }

      var rankTerm = log1pexp(-delta);
      rankSum += rankTerm;
      var s = -sigmoid(-delta) / b;

      for (var d2 = 0; d2 < dim; d2 += 1) {
        var xd = E[un * dim + d2];
        var yd = E[inode * dim + d2];
        var zd = E[jnode * dim + d2];
        grad[un * dim + d2] += s * (yd - zd);
        grad[inode * dim + d2] += s * xd;
        grad[jnode * dim + d2] += -s * xd;
      }

      [un, inode, jnode].forEach(function (node) {
        var sq = 0;
        var val;
        for (var d3 = 0; d3 < dim; d3 += 1) {
          val = E[node * dim + d3];
          sq += val * val;
          grad[node * dim + d3] += (reg / b) * val;
        }
        regSum += (reg / (2 * b)) * sq;
      });

      triples.push({ u: u, i: i, j: j, delta: delta });
    }

    return {
      loss: rankSum / b + regSum,
      rankLoss: rankSum / b,
      regLoss: regSum,
      grad: grad,
      triples: triples
    };
  }

  function createSim(options) {
    var opts = Object.assign(
      { dim: 2, epochs: 12, batchSize: 3, lr: 0.05, reg: 0.005, seed: 7 },
      options || {}
    );
    var dim = opts.dim;
    var epochs = opts.epochs;
    var batchSize = opts.batchSize;
    var lr = opts.lr;
    var reg = opts.reg;
    var seed = opts.seed;
    var nodes = U + I;
    var batchesPerEpoch = Math.ceil(EDGES.length / batchSize);

    var rng;
    var E;
    var m;
    var v;
    var t;
    var epoch;
    var order;
    var orderPos;
    var batchInEpoch;
    var stepCount;
    var history;
    var lastBatch;
    var done;

    function row(node) {
      var start = node * dim;
      return E.subarray(start, start + dim);
    }

    function sampleNegative(u) {
      if (KNOWN[u].every(Boolean)) {
        throw new Error("No unseen items for user " + u);
      }
      var j = Math.floor(rng() * I);
      while (KNOWN[u][j]) {
        j = Math.floor(rng() * I);
      }
      return j;
    }

    function shuffleOrder() {
      order = [];
      for (var k = 0; k < EDGES.length; k += 1) order.push(k);
      for (var x = order.length - 1; x > 0; x -= 1) {
        var y = Math.floor(rng() * (x + 1));
        var tmp = order[x];
        order[x] = order[y];
        order[y] = tmp;
      }
      orderPos = 0;
      batchInEpoch = 0;
    }

    function startEpoch(nextEpoch) {
      epoch = nextEpoch;
      shuffleOrder();
    }

    function reset() {
      rng = mulberry32(seed);
      E = new Float32Array(nodes * dim);
      for (var k = 0; k < nodes * dim; k += 1) {
        E[k] = normal(rng) * 0.05;
      }
      m = new Float32Array(nodes * dim);
      v = new Float32Array(nodes * dim);
      t = 0;
      stepCount = 0;
      history = [];
      lastBatch = null;
      done = false;
      epoch = 0;
      startEpoch(1);
    }

    function adamStep(grad) {
      t += 1;
      var beta1 = 0.9;
      var beta2 = 0.999;
      var eps = 1e-8;
      var bc1 = 1 - Math.pow(beta1, t);
      var bc2 = 1 - Math.pow(beta2, t);
      for (var k = 0; k < nodes * dim; k += 1) {
        var g = grad[k];
        m[k] = beta1 * m[k] + (1 - beta1) * g;
        v[k] = beta2 * v[k] + (1 - beta2) * g * g;
        var mhat = m[k] / bc1;
        var vhat = v[k] / bc2;
        E[k] -= lr * mhat / (Math.sqrt(vhat) + eps);
      }
    }

    function stepBatch() {
      if (done) return null;
      if (orderPos >= order.length) startEpoch(epoch + 1);
      var start = orderPos;
      var end = Math.min(start + batchSize, order.length);
      var batchIdx = order.slice(start, end);
      var edges = batchIdx.map(function (idx) { return EDGES[idx]; });
      var negs = edges.map(function (edge) { return sampleNegative(edge[0]); });

      var result = batchLossGrad(E, dim, edges, negs, reg);
      adamStep(result.grad);

      stepCount += 1;
      batchInEpoch += 1;
      history.push({ step: stepCount, epoch: epoch, loss: result.loss });

      lastBatch = {
        step: stepCount,
        epoch: epoch,
        batchInEpoch: batchInEpoch,
        triples: result.triples,
        loss: result.loss,
        rankLoss: result.rankLoss,
        regLoss: result.regLoss,
        gradNorm: Math.sqrt(result.grad.reduce(function (acc, g) { return acc + g * g; }, 0))
      };

      orderPos = end;
      if (orderPos >= order.length && epoch >= epochs) {
        done = true;
      }
      return lastBatch;
    }

    function score(u, i) {
      var total = 0;
      var uStart = u * dim;
      var iStart = (U + i) * dim;
      for (var d = 0; d < dim; d += 1) {
        total += E[uStart + d] * E[iStart + d];
      }
      return total;
    }

    function allScores() {
      var out = [];
      for (var u = 0; u < U; u += 1) {
        var rowOut = [];
        for (var i = 0; i < I; i += 1) rowOut.push(score(u, i));
        out.push(rowOut);
      }
      return out;
    }

    function tripleEval(u, i, j) {
      var delta = score(u, i) - score(u, j);
      return {
        u: u,
        i: i,
        j: j,
        posScore: score(u, i),
        negScore: score(u, j),
        delta: delta,
        loss: log1pexp(-delta)
      };
    }

    function getProgress() {
      return {
        epoch: epoch,
        epochs: epochs,
        batchInEpoch: batchInEpoch,
        batchesPerEpoch: batchesPerEpoch,
        step: stepCount,
        done: done,
        dim: dim,
        lr: lr,
        reg: reg,
        batchSize: batchSize,
        seed: seed
      };
    }

    reset();

    return {
      reset: reset,
      stepBatch: stepBatch,
      score: score,
      allScores: allScores,
      tripleEval: tripleEval,
      getProgress: getProgress,
      getHistory: function () { return history; },
      getLastBatch: function () { return lastBatch; },
      getEmbedding: function () { return E; },
      U: U,
      I: I,
      dim: dim,
      EDGES: EDGES,
      KNOWN: KNOWN,
      POSITIVES: POSITIVES,
      NEGATIVES: NEGATIVES
    };
  }

  return {
    U: U,
    I: I,
    EDGES: EDGES,
    KNOWN: KNOWN,
    POSITIVES: POSITIVES,
    NEGATIVES: NEGATIVES,
    createSim: createSim,
    _internals: {
      mulberry32: mulberry32,
      sigmoid: sigmoid,
      log1pexp: log1pexp,
      batchLossGrad: batchLossGrad
    }
  };
});
