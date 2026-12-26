import test from 'node:test'
import assert from 'node:assert/strict'
import { metrics, summarizeCurve, summarizePairs } from '../src/metrics.mjs'

const q = [
  { label: 'a', group: 'x' }, { label: 'a', group: 'y' },
  { label: 'a', group: 'y' }, { label: 'b', group: 'x' },
  { label: 'c', group: 'y' },
]
const base = { supportIds: ['b', 'a'], ranks: [1, 1, 1, 4, 1] }
const swap = { supportIds: ['c', 'a'], ranks: [2, 1, 1, 1, 3] }
const close = (x, expected) => assert.ok(Math.abs(x - expected) < 1e-12)

test('top-k is per query and macro recall gives equal weight to represented labels', () => {
  assert.deepEqual(metrics(q, base.ranks), {
    top1: 4 / 5, top3: 4 / 5, macroRecall: 2 / 3,
    perClass: [{ label: 'a', count: 3, correct: 3 }, { label: 'b', count: 1, correct: 0 },
      { label: 'c', count: 1, correct: 1 }],
  })
  assert.equal(metrics(q, swap.ranks).top3, 1)
  for (const ranks of [[], [1], [0, 2, 1, 3, 3]]) assert.throws(() => metrics(q, ranks), /rank/)
})

test('paired macro difference, collateral errors and lost survey classes use separate denominators', () => {
  const pair = summarizePairs(q, [[base, swap]], new Set(['a', 'b']))
  close(pair.affected.delta.mean, 1 / 3)
  assert.equal(pair.affected.count, 4)
  assert.equal(pair.affected.labels, 2)
  close(pair.allTop1Delta, -1 / 5)
  assert.equal(pair.perClass[2].deltaRecall, -1)
  const x = pair.surveys.find(s => s.group === 'x')
  assert.deepEqual(x.omitted.missing, ['b'])
  assert.equal(x.omitted.labels, 1)
  assert.equal(x.omitted.count, 2)
  assert.equal(x.omitted.delta.mean, 0)
  assert.equal(x.alone.delta.mean, 0)
})

test('spread is across paired draws and repeated support sets count only once', () => {
  const pair = summarizePairs(q, [[base, swap], [swap, base]], new Set(['a', 'b']))
  close(pair.affected.delta.mean, 0)
  close(pair.affected.delta.sd, 1 / 3)
  const curve = summarizeCurve(q, [base, { ...base, supportIds: ['a', 'b'] }, swap])
  assert.equal(curve.distinctSupports, 2)
  close(curve.macroRecallSD, Math.sqrt(2) / 27)
})
