/** Deterministic, support-only classifiers for frozen image embeddings. */
export const HEADS = Object.freeze(['cl2n', 'cosine', 'linear'])

const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0)

function unit(vector, dimension, allowZero = false) {
  if (!Array.isArray(vector) || !dimension || vector.length !== dimension) {
    throw new TypeError('Expected a nonempty vector of the fitted dimension')
  }
  // Scaling first also handles finite inputs whose squared norm would overflow.
  let scale = 0
  for (const value of vector) {
    if (!Number.isFinite(value)) throw new TypeError('Vector entries must be finite numbers')
    scale = Math.max(scale, Math.abs(value))
  }
  if (scale === 0) {
    if (allowZero) return vector.map(() => 0)
    throw new RangeError('Input vectors must be nonzero')
  }
  const scaled = vector.map(x => x / scale)
  const length = Math.sqrt(dot(scaled, scaled))
  return scaled.map(x => x / length)
}

function mean(vectors) {
  const sum = Array(vectors[0].length).fill(0)
  for (const vector of vectors) {
    for (let i = 0; i < sum.length; i++) sum[i] += vector[i]
  }
  return sum.map(x => x / vectors.length)
}

function prototypes(name, classes, dimension) {
  if (name === 'cosine') {
    // Antipodal exemplars can cancel exactly. A zero prototype scores zero.
    const centers = classes.map(xs => unit(mean(xs), dimension, true))
    return { predict: x => centers.map(c => dot(x, c)) }
  }
  const center = mean(classes.flat())
  const transform = x => unit(x.map((v, i) => v - center[i]), dimension, true)
  // CL2N normalizes centered examples, leaving their class means unnormalized.
  const centers = classes.map(xs => mean(xs.map(transform)))
  return {
    predict(x) {
      const z = transform(x)
      return centers.map(c => -c.reduce((sum, v, i) => sum + (v - z[i]) ** 2, 0))
    }
  }
}

// Multinomial logistic probe, C = 1. Minimize the SUM of negative log
// likelihoods plus 0.5 * ||W||². The last entry per class is a free intercept.
function linear(classes, dimension) {
  const stride = dimension + 1
  function logits(params, x) {
    return classes.map((_, k) => {
      const offset = k * stride
      let score = params[offset + dimension]
      for (let i = 0; i < dimension; i++) score += params[offset + i] * x[i]
      return score
    })
  }

  function evaluate(params) {
    const gradient = params.slice()
    for (let j = dimension; j < gradient.length; j += stride) gradient[j] = 0
    let loss = dot(gradient, gradient) / 2
    for (const [label, examples] of classes.entries()) {
      for (const x of examples) {
        const scores = logits(params, x)
        const peak = Math.max(...scores)
        const exp = scores.map(s => Math.exp(s - peak))
        const total = exp.reduce((sum, v) => sum + v, 0)
        loss += peak - scores[label] + Math.log(total)
        for (let k = 0; k < classes.length; k++) {
          const delta = exp[k] / total - Number(k === label)
          const offset = k * stride
          for (let i = 0; i < dimension; i++) gradient[offset + i] += delta * x[i]
          gradient[offset + dimension] += delta
        }
      }
    }
    if (!Number.isFinite(loss)) throw new Error('Non-finite linear objective')
    return { loss, gradient }
  }

  let params = new Float64Array(stride * classes.length)
  let state = evaluate(params)
  let step = 1
  for (let iterations = 0; iterations <= 2000; iterations++) {
    const gradientNorm = Math.sqrt(dot(state.gradient, state.gradient))
    if (gradientNorm <= 1e-7) {
      return {
        predict: x => logits(params, x),
        diagnostics: Object.freeze({ iterations, gradientNorm, loss: state.loss })
      }
    }
    // Backtrack until the directional derivative is still downhill at the
    // trial point. Convexity guarantees descent, even near roundoff in loss.
    while (true) {
      const trial = params.map((v, i) => v - step * state.gradient[i])
      const next = evaluate(trial)
      if (dot(next.gradient, state.gradient) >= 0) {
        params = trial
        state = next
        step *= 1.5
        break
      }
      step /= 2
      if (step < 1e-14) throw new Error('Linear line search failed')
    }
  }
  throw new Error('Linear probe did not converge')
}

/**
 * Each support row has a unique id, a label, a group, split "support",
 * source "local" or "external", and a finite nonzero number[] vector.
 * Scores follow labels in lexical order and are uncalibrated. Higher wins.
 */
export function fitHead(name, support) {
  if (!HEADS.includes(name)) throw new TypeError('Unknown head')
  if (!Array.isArray(support) || !support.length) throw new TypeError('Expected support rows')
  const dimension = support[0]?.vector?.length
  const ids = new Set()
  const byLabel = new Map()
  for (const row of support) {
    if (row?.split !== 'support') throw new TypeError('Only support rows may be fitted')
    const { id, label, group, source, vector } = row
    if (![id, label, group].every(v => typeof v === 'string' && v.trim())) {
      throw new TypeError('Expected nonempty string id, label and group')
    }
    if (source !== 'local' && source !== 'external') throw new TypeError('Invalid support source')
    if (ids.has(id)) throw new Error('Duplicate support id')
    ids.add(id)
    if (!byLabel.has(label)) byLabel.set(label, new Map())
    const groups = byLabel.get(label)
    if (groups.has(group)) throw new Error('Repeated group within a class')
    groups.set(group, unit(vector, dimension))
  }
  if (byLabel.size < 2) throw new RangeError('At least two classes required')
  const labels = Object.freeze([...byLabel.keys()].sort())
  // Canonical order keeps floating-point reductions independent of row order.
  const classes = labels.map(label => {
    const groups = byLabel.get(label)
    return [...groups.keys()].sort().map(key => groups.get(key))
  })
  const { predict, diagnostics } = name === 'linear'
    ? linear(classes, dimension)
    : prototypes(name, classes, dimension)
  const scores = vector => predict(unit(vector, dimension))
  function rank(vector) {
    const values = scores(vector)
    // Stable sort preserves lexical label order on equal scores.
    return labels.map((_, i) => i).sort((i, j) => values[j] - values[i]).map(i => labels[i])
  }
  return Object.freeze({ labels, scores, rank, diagnostics })
}
