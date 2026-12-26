import assert from 'node:assert/strict'
import test from 'node:test'
import { syntheticData, validateData } from '../src/data.mjs'

const groups = rows => new Set(rows.map(row => row.group))

test('synthetic data repeats exactly without sharing mutable vectors', () => {
  const rows = syntheticData()
  const fresh = syntheticData()
  assert.deepEqual(rows, fresh)
  assert.equal(validateData(rows, 10), undefined)
  assert.deepEqual(rows, fresh)
  assert.equal(new Set(rows.map(row => row.vector)).size, rows.length)
  assert.notStrictEqual(rows[0].vector, fresh[0].vector)
  assert.equal(rows[0].vector.length, 12)
})

test('support includes repeated views and local replacements for only four classes', () => {
  const support = syntheticData().filter(row => row.split === 'support')
  const labels = [...new Set(support.map(row => row.label))].sort()
  assert.deepEqual(labels, ['A', 'B', 'C', 'D', 'E', 'F'])
  const counts = source => labels.map(label =>
    groups(support.filter(row => row.label === label && row.source === source)).size)
  assert.deepEqual(counts('external'), [10, 10, 10, 10, 10, 10])
  assert.deepEqual(counts('local'), [3, 3, 2, 2, 0, 0])
  const views = [...groups(support)].map(group => support.filter(row => row.group === group).length)
  assert.deepEqual([...new Set(views)].sort(), [1, 2, 3])
})

test('local query surveys vary in size and class coverage', () => {
  const query = syntheticData().filter(row => row.split === 'query')
  assert.ok(query.every(row => row.source === 'local'))
  assert.equal(groups(query).size, 5)
  assert.equal(query.length, 45)
  for (const group of groups(query)) {
    const labels = new Set(query.filter(row => row.group === group).map(row => row.label))
    assert.ok(labels.size > 1 && labels.size < 6)
  }
  assert.deepEqual(Array.from('ABCDEF', label => query.filter(row => row.label === label).length),
    [15, 9, 7, 5, 6, 3])
})

const a = { id: 'a', label: 'A', group: 'g1', split: 'support', source: 'external', vector: [0, 1] }
const b = { ...a, id: 'b', group: 'g2', vector: [1, 0] }
const query = { ...a, id: 'q', group: 'survey', split: 'query', source: 'local' }

test('support-only distractors and multiple classes in the same support group are valid', () => {
  const distractor = { ...a, label: 'B', id: 'c' }
  validateData([query, a, distractor], 1)
  assert.throws(() => validateData([query, a, b, distractor], 2), /Class B/)
})

test('repeated views and local groups cannot fill an external shot budget', () => {
  validateData([a, b, query], 2)
  assert.throws(() => validateData([a, { ...b, group: a.group }, query], 2), /distinct external/)
  assert.throws(() => validateData([a, { ...b, source: 'local' }, query], 2), /distinct external/)
  assert.throws(() => validateData([a, { ...query, label: 'B' }], 1), /Class B/)
  assert.throws(() => validateData([a, { ...b, source: 'local', label: 'B' }, query], 1), /Class B/)
})

test('invalid partitions, duplicate IDs and group leakage are rejected', () => {
  assert.throws(() => validateData([a], 1), /query/)
  assert.throws(() => validateData([query], 1), /external/)
  assert.throws(() => validateData([a, { ...query, id: a.id }], 1), /Duplicate/)
  assert.throws(() => validateData([a, { ...b, split: 'other' }, query], 1), /split/)
  assert.throws(() => validateData([a, { ...b, source: 'other' }, query], 1), /source/)
  assert.throws(() => validateData([a, { ...query, source: 'external' }], 1), /local/)
  const local = { ...b, source: 'local' }
  assert.throws(() => validateData([a, local, { ...query, group: local.group }], 1), /Group/)
  assert.throws(() => validateData([a, { ...local, group: a.group }, query], 1), /Group/)
})

test('non-numeric, sparse, zero and inconsistent vectors are rejected', () => {
  for (const vector of [null, [], [1], [0, -0], [NaN, 1], [Infinity, 0], [1, '0'], [1, ,]]) {
    assert.throws(() => validateData([a, { ...query, vector }], 1), /vector/i)
  }
})

test('data and shot counts have a fixed schema', () => {
  for (const shots of [0, -1, 1.5, NaN, Infinity, '1', undefined]) {
    assert.throws(() => validateData([a, query], shots), /maxShots/)
  }
  for (const rows of [null, [], {}]) assert.throws(() => validateData(rows, 1), /array/)
  for (const row of [null, {}, Object.create(b), { ...b, extra: 1 }]) {
    assert.throws(() => validateData([a, row, query], 1), /plain object/)
  }
  for (const key of ['id', 'label', 'group']) {
    for (const value of ['', '  ', null, 0]) {
      assert.throws(() => validateData([a, { ...b, [key]: value }, query], 1), /string/)
    }
  }
})
