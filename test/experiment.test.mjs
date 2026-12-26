import test from 'node:test'
import assert from 'node:assert/strict'
import { syntheticData } from '../src/data.mjs'
import { experiment } from '../src/experiment.mjs'
import { HEADS } from '../src/heads.mjs'
import { drawSupport, selectSupport } from '../src/sample.mjs'

const rows = syntheticData()
const support = rows.filter(row => row.split === 'support')
const options = { seed: 17, draws: 3 }

test('same inputs reproduce results, independent of row order and later draws', () => {
  const a = experiment(rows, options)
  assert.deepEqual(experiment(rows.toReversed(), options), a)
  const short = experiment(rows, { ...options, draws: 1 })
  assert.deepEqual(short.records, a.records.filter(r => r.draw === 0))
  assert.notDeepEqual(experiment(rows, { ...options, seed: 18 }).records[0].supportIds,
    a.records[0].supportIds)
})

test('editing a report cannot change a future experiment', () => {
  const settings = experiment(rows, { draws: 1 }).report.settings
  for (const list of [settings.shots, settings.pairedShots, settings.heads]) list.pop()
  const next = experiment(rows, { draws: 1 }).report
  assert.deepEqual(next.settings.shots, [1, 2, 3, 5])
  assert.deepEqual(next.settings.pairedShots, [2, 5])
  assert.equal(next.curve.length, 12)
  assert.equal(next.comparisons.length, 6)
})

test('additional frames of an encounter cannot increase its chance of selection', () => {
  const extra = Array.from({ length: 30 }, (_, i) => ({ ...support[0], id: 'copy-' + i }))
  const groups = pool => selectSupport(drawSupport(pool, 42, 2, 5), 5).map(row => row.group)
  assert.deepEqual(groups(support.concat(extra)), groups(support))
  assert.throws(() => drawSupport(rows, 1, 0, 5), /Support/)
  assert.throws(() => drawSupport(support, 1, 0, 11), /Insufficient/)
  assert.throws(() => selectSupport(drawSupport(support, 1, 0, 5), 6), /budget/)
})

test('nested shots, exactly one view per class/group, matched swaps and identical head inputs', () => {
  const { records, report } = experiment(rows, options)
  const byId = new Map(rows.map(row => [row.id, row]))
  assert.equal(report.queryIds.length, 45)
  assert.equal(records.length, options.draws * 6 * HEADS.length)
  for (const r of records) {
    const find = (shots, condition) => records.find(other => other.head === 'cl2n' &&
      other.draw === r.draw && other.shots === shots && other.condition === condition)
    assert.deepEqual(r.supportIds, find(r.shots, r.condition).supportIds)
    assert.equal(r.supportIds.length, 6 * r.shots)
    assert.equal(r.ranks.length, report.queryIds.length)
    assert.ok(r.ranks.every(value => Number.isInteger(value) && value >= 1 && value <= 6))
    for (const label of report.labels) {
      const chosen = rec => rec.supportIds.map(id => byId.get(id)).filter(row => row.label === label)
      const actual = chosen(r)
      const changed = r.condition === 'swap' && 'ABCD'.includes(label)
      const prefix = r.shots - Number(changed)
      assert.equal(actual.length, r.shots)
      assert.equal(new Set(actual.map(row => row.group)).size, r.shots)
      assert.ok(actual.every(row => row.split === 'support'))
      assert.deepEqual(actual.slice(0, prefix), chosen(find(5, 'external')).slice(0, prefix))
      assert.equal(actual.filter(row => row.source === 'local').length, Number(changed))
      if (changed) assert.equal(actual.at(-1).id, chosen(find(2, 'swap')).at(-1).id)
    }
  }
})

test('adding a query cannot change fitting or the prediction ranks on other queries', () => {
  const original = experiment(rows, options)
  const variant = experiment([...rows, { ...rows.at(-1), id: 'zzz', vector: Array(12).fill(1) }], options)
  assert.equal(variant.report.queryIds.at(-1), 'zzz')
  assert.deepEqual(variant.records.map(r => ({ ...r, ranks: r.ranks.slice(0, -1) })), original.records)
})

test('validation precedes sampling, including rows that might never be drawn', () => {
  for (const draws of [0, 1.25, 1001]) assert.throws(() => experiment(rows, { draws }), /draws/)
  for (const seed of [-1, NaN, '42']) assert.throws(() => experiment(rows, { seed }), /seed/)
  const conflict = { ...rows.at(-1), id: 'new', group: support[0].group }
  assert.throws(() => experiment([...rows, conflict], options), /Group/)
  assert.throws(() => experiment([...rows, { ...conflict, split: 'test' }], options), /split/)
})

test('distractor classes stay in the vocabulary while undefined contrasts are explicit', () => {
  const subset = rows.filter(row => row.split === 'support' || row.label === 'F')
  const { report } = experiment(subset, { draws: 1 })
  assert.equal(report.labels.length, 6)
  for (const pair of report.comparisons) {
    assert.equal(pair.affected.delta, null)
    assert.equal(pair.perClass.length, 1)
    assert.equal(pair.perClass[0].label, 'F')
  }
})
