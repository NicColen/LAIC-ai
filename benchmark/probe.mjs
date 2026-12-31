// Post hoc check, separate from the predeclared allocation comparisons.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { readFeatures, sha256 } from '../src/features.mjs'
import { fitHead } from '../src/heads.mjs'

const [directory, allocation] = process.argv.slice(2)
if (!directory || !allocation) throw new Error('Usage: node benchmark/probe.mjs WATERBIRD_RUN ALLOCATION_DIR')
const read = name => readFileSync(join(allocation, name))
const inputs = JSON.parse(read('inputs.json'))
const report = JSON.parse(read('summary.json'))
const trace = read('draws.jsonl')
assert.equal(inputs.drawsSha256, sha256(trace))
const records = trace.toString().trim().split('\n').map(line => JSON.parse(line))
assert.equal(records.length, report.draws)
const { rows } = readFeatures(readFileSync(join(directory, 'vectors.json')), inputs.featuresSha256)
const byId = new Map(rows.map(row => [row.id, row]))
const queries = inputs.queryIds.map(id => byId.get(id))
assert.deepEqual(inputs.queryIds, rows.filter(row => row.split === 'query').map(r => r.id).sort())

// Both groups contain three species with eight queries each per draw.
const totals = () => ({ fourPredictions: 0, fourCorrect: 0, twoCorrect: 0 })
const original = totals()
const adjusted = totals()
let fourTruth = 0
for (const { arms } of records) {
  const support = arms.targeted.ids.map(id => byId.get(id))
  const model = fitHead('linear', support)
  const counts = model.labels.map(label => support.filter(r => r.label === label).length)
  assert.deepEqual(counts.toSorted(), [2, 2, 2, 4, 4, 4])
  for (const [i, row] of queries.entries()) {
    const truth = model.labels.indexOf(row.label)
    const scores = model.scores(row.vector)
    const rank = model.rank(row.vector).indexOf(row.label) + 1
    assert.equal(rank, arms.targeted.ranks.linear[i])
    fourTruth += Number(counts[truth] === 4)
    function count(values, stats) {
      const prediction = values.indexOf(Math.max(...values))
      if (counts[prediction] === 4) stats.fourPredictions++
      if (prediction === truth) {
        if (counts[truth] === 4) stats.fourCorrect++
        else stats.twoCorrect++
      }
    }
    count(scores, original)
    // Holding the fitted weights fixed, subtract log(4/2) on four-shot
    // classes. This is a sensitivity check, not part of any selection rule.
    count(scores.map((s, k) => s - Math.log(counts[k] / 2)), adjusted)
  }
}
const predictions = records.length * queries.length
assert.equal(fourTruth * 2, predictions)
assert.ok(Math.abs((original.fourCorrect + original.twoCorrect) / predictions -
  report.byHead.linear.targeted.recall) < 1e-10)
console.log('POST_HOC_PROBE', JSON.stringify({ predictions, fourTruth, original, adjusted }))
