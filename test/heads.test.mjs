import test from 'node:test'
import assert from 'node:assert/strict'
import { HEADS, fitHead } from '../src/heads.mjs'

function row(label, vector, group = label) {
  return { id: label + ':' + group, label, group, split: 'support', source: 'external', vector }
}

function close(actual, expected, tolerance = 1e-12) {
  assert.ok(Math.abs(actual - expected) < tolerance, `${actual} differs from ${expected}`)
}

test('CL2N centers queries using the normalized support alone', () => {
  const support = [row('B', [0, 10]), row('A', [2, 0])]
  const fit = fitHead('cl2n', support)
  // Mean (1/2, 1/2), prototypes ±(1,-1)/sqrt(2), query (-3,-1)/sqrt(10).
  const scores = fit.scores([-1, 0])
  close(scores[0], -2 - 2 / Math.sqrt(5))
  close(scores[1], -2 + 2 / Math.sqrt(5))
  assert.deepEqual(fit.rank([-1, 0]), ['B', 'A'])
  fit.rank([0, 1])
  assert.deepEqual(fit.scores([-1, 0]), scores)
})

test('only cosine renormalizes the prototypes after averaging', () => {
  const support = [
    row('A', [2, 0], 'east'), row('A', [0, 3], 'north'),
    row('B', [-4, 0], 'west'), row('B', [0, -1], 'south')
  ]
  const cl2n = fitHead('cl2n', support)
  const cosine = fitHead('cosine', support)
  assert.deepEqual(cl2n.scores([1, 0]), [-0.5, -2.5])
  const scores = cosine.scores([1, 0])
  close(scores[0], Math.SQRT1_2)
  close(scores[1], -Math.SQRT1_2)
})

test('zero centered vectors and canceled cosine prototypes have finite scores', () => {
  const same = [row('A', [1]), row('B', [2])]
  for (const score of fitHead('cl2n', same).scores([3])) close(score, 0)
  const opposite = [row('A', [1]), row('A', [-1], 'other'), row('B', [1])]
  assert.deepEqual(fitHead('cosine', opposite).scores([2]), [0, 1])
})

test('multinomial C=1 satisfies the summed-loss optimum on orthogonal exemplars', () => {
  const support = [row('A', [2, 0, 0]), row('B', [0, 1, 0]), row('C', [0, 0, 4])]
  const fit = fitHead('linear', support)
  const [a, b, c] = fit.scores([1, 0, 0])
  // Symmetry gives zero biases and columns (a, -a/2, -a/2) up to permutation.
  // Stationarity of the diagonal weight requires a + softmax(A) - 1 = 0.
  close(b, -a / 2, 1e-7)
  close(c, -a / 2, 1e-7)
  close(a + 1 / (1 + 2 * Math.exp(b - a)), 1, 1e-7)
  const objective = 3 * (Math.log1p(2 * Math.exp(b - a)) + (a*a + b*b + c*c) / 2)
  close(fit.diagnostics.loss, objective)
  assert.ok(fit.diagnostics.iterations > 0 && fit.diagnostics.gradientNorm <= 1e-7)
})

test('unpenalized intercepts recover empirical odds with identical features', () => {
  const fit = fitHead('linear', [
    row('A', [1, 0]), row('A', [1, 0], 'other'), row('B', [1, 0])
  ])
  // On an orthogonal query the difference of logits is the bias difference.
  const [a, b] = fit.scores([0, 1])
  close(a - b, Math.log(2), 1e-6)
  close(fit.diagnostics.loss, 3 * Math.log(3) - 2 * Math.log(2))
})

for (const name of HEADS) {
  test(`${name} ranks deterministically, breaks ties lexically and normalizes finite extremes`, () => {
    const rows = [row('Z', [1, 0], 'shared'), row('A', [-1, 0], 'shared')]
    rows[1].source = 'local'
    const fit = fitHead(name, rows)
    assert.deepEqual(fit.labels, ['A', 'Z'])
    assert.deepEqual(fit.rank([0, 1]), ['A', 'Z'])
    assert.deepEqual(fit.rank([1, 0]), ['Z', 'A'])
    assert.deepEqual(fit.scores([Number.MAX_VALUE, 0]), fit.scores([Number.MIN_VALUE, 0]))
    assert.deepEqual(fit.scores([2, 0]), fitHead(name, rows.toReversed()).scores([1, 0]))
  })

  test(`${name} rejects held-out rows, repeated support and invalid vectors`, () => {
    const rows = [row('A', [1, 0]), row('B', [0, 1])]
    const fit = fitHead(name, rows)
    const extra = changes => fitHead(name, [...rows, { ...row('A', [1, 2], 'extra'), ...changes }])
    assert.throws(() => fitHead(name, rows.slice(0, 1)), /two classes/)
    for (const split of ['query', 'validation', 'test', undefined]) {
      assert.throws(() => extra({ split }), /support/)
    }
    assert.throws(() => extra({ id: rows[0].id }), /Duplicate/)
    assert.throws(() => extra({ group: rows[0].group }), /Repeated group/)
    assert.throws(() => extra({ source: 'other' }), /source/)
    for (const vector of [null, [], [1], [0, 0], [NaN, 1], [Infinity, 0], ['1', 2], Array(2)]) {
      assert.throws(() => extra({ vector }), /dimension|nonzero|finite/)
      assert.throws(() => fit.rank(vector), /dimension|nonzero|finite/)
    }
  })
}

test('unknown heads fail explicitly', () => {
  assert.throws(() => fitHead('foo', []), /Unknown head/)
})
