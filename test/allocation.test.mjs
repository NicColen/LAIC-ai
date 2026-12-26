import test from 'node:test'
import assert from 'node:assert/strict'
import { allocate, allocationStudy, comparePaired, mostDiverse, randomQuotaControl } from '../src/allocation.mjs'
import { drawSupport, selectSupport } from '../src/sample.mjs'
import { fitHead } from '../src/heads.mjs'

function fixture() {
  const rows = []
  for (let i = 0; i < 6; i++) {
    for (let j = 0; j < 16; j++) {
      const id = i + '-' + j
      const x = Array(6).fill(0)
      x[i] = 1
      x[(i + 1) % 6] = j === 1 ? 4 : (j + i) / 20
      rows.push({ id, label: String(i), group: id, vector: x.map(v => v / Math.hypot(...x)),
        source: j < 8 ? 'external' : 'local', split: j < 8 ? 'support' : 'query' })
    }
  }
  return rows
}

const support = fixture().filter(r => r.split === 'support')
const counts = rows => [...Map.groupBy(rows, r => r.label).values()].map(group => group.length).sort()
const options = { seed: 9, draws: 3, heads: ['cl2n', 'cosine'] }

test('same twelve starting supports, exactly eighteen per arm and nested uniform selection', () => {
  for (let d = 0; d < 6; d++) {
    const { plan, initial, ranked, selected } = allocate(support, 42, d)
    const previous = drawSupport(support, 42, d, 5)
    assert.deepEqual(selected.uniform, selectSupport(previous, 3))
    assert.deepEqual(initial, selectSupport(previous, 2))
    for (const [name, rows] of Object.entries(selected)) {
      assert.ok(initial.every(row => rows.includes(row)))
      assert.equal(new Set(rows.map(r => r.group)).size, 18)
      assert.deepEqual(counts(rows), name === 'targeted' ? [2,2,2,4,4,4] : [3,3,3,3,3,3])
    }
    for (const [i, item] of ranked.entries()) {
      const chosen = selected.targeted.filter(r => r.label === item.label)
      assert.deepEqual(chosen, plan.find(p => p.label === item.label).external.slice(0, i < 3 ? 4 : 2))
      if (i) {
        const prior = ranked[i - 1]
        assert.ok(prior.misses > item.misses ||
          (prior.misses === item.misses && prior.margin <= item.margin))
      }
      const misses = initial.filter(row => row.label === item.label).filter(row => {
        const fit = fitHead('cl2n', initial.filter(other => other.id !== row.id))
        return fit.rank(row.vector)[0] !== row.label
      }).length
      assert.equal(misses, item.misses)
    }
  }
})

test('diverse chooses the largest minimum cosine distance and breaks ties by seeded order', () => {
  const a = { vector: [1, 0] }, b = { vector: [0, 1] }
  const middle = { vector: [Math.SQRT1_2, Math.SQRT1_2] }
  const opposite = { vector: [-1, 0] }
  assert.equal(mostDiverse([a, b], [a, b, middle, opposite]), opposite)
  assert.equal(mostDiverse([a, b], [b, a]), b)
  assert.equal(mostDiverse([a, b], [b, middle]), middle)
})

test('all twenty uneven quota placements occur once in the matched control', () => {
  const { plan, selected } = allocate(support, 42, 0)
  const sets = [...randomQuotaControl(plan)]
  const signature = rows => rows.map(r => r.id).join(',')
  assert.equal(sets.length, 20)
  assert.equal(new Set(sets.map(signature)).size, 20)
  assert.ok(sets.every(rows => counts(rows).join(',') === '2,2,2,4,4,4'))
  assert.ok(sets.some(rows => signature(rows) === signature(selected.targeted)))
})

test('new query vectors and permuted labels cannot change allocations', () => {
  const rows = fixture()
  const a = allocationStudy(rows, options)
  assert.deepEqual(allocationStudy(rows.toReversed(), options), a)
  for (const row of rows.filter(r => r.split === 'query')) {
    row.label = String((Number(row.label) + 1) % 6)
    row.vector = [1,0,0,0,0,0]
  }
  const b = allocationStudy(rows, options)
  for (const [i, draw] of a.records.entries()) {
    assert.deepEqual(draw.ranked, b.records[i].ranked)
    for (const name of Object.keys(draw.arms)) {
      assert.deepEqual(draw.arms[name].ids, b.records[i].arms[name].ids)
    }
  }
  assert.notDeepEqual(a.report.byHead, b.report.byHead)
  assert.equal(Object.values(a.report.priorityCounts).reduce((a,b) => a+b), 3 * options.draws)
})

test('unselected vectors cannot affect the weakness ranking', () => {
  const rows = structuredClone(support)
  const a = allocate(rows, 42, 0)
  for (const row of rows.filter(r => !a.initial.includes(r))) row.vector = [1,0,0,0,0,0]
  const b = allocate(rows, 42, 0)
  assert.deepEqual(a.ranked, b.ranked)
})

test('paired contrast uses within-draw differences and counts ties', () => {
  const result = comparePaired([0, 1, 0.5], [0.5, 0.5, 0.5])
  assert.equal(result.gain, 0)
  assert.equal(result.pairedSD, Math.sqrt(1/6))
  assert.deepEqual([result.wins, result.ties, result.losses], [1,1,1])
  assert.throws(() => comparePaired([1], []), /Unpaired/)
})

test('incomplete, non-unit, linked or mixed pools fail closed', () => {
  assert.throws(() => allocate(fixture(), 1, 0), /independent/)
  assert.throws(() => allocationStudy(fixture().slice(1), options), /groups/)
  const rows = fixture()
  rows[0].vector = [1,1,1,1,1,1]
  assert.throws(() => allocationStudy(rows, options), /unit/)
  rows[0].group = rows.at(-1).group
  assert.throws(() => allocationStudy(rows, options), /Group/)
})
