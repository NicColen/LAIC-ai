import assert from 'node:assert/strict'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { allocationStudy } from '../src/allocation.mjs'
import { readFeatures, sha256 } from '../src/features.mjs'

const [directory, output] = process.argv.slice(2)
if (!directory || !output) {
  throw new Error('Usage: node benchmark/allocate.mjs WATERBIRD_RUN NEW_OUTPUT_DIRECTORY')
}
const read = path => readFileSync(join(directory, path))
const previous = JSON.parse(read('results/summary.json'))
const original = read('results/draws.jsonl').toString().trim().split('\n').map(line => JSON.parse(line))
const lock = JSON.parse(readFileSync(new URL('./waterbirds-v1.json', import.meta.url)))
const snapshotSha256 = sha256(JSON.stringify(lock))
assert.equal(snapshotSha256, '1b58aa635925241b5a48dba70049c87866d5a43a4df94af437504b4e4bc82026')
assert.deepEqual(JSON.parse(read('snapshot.json')), lock)
assert.equal(sha256(read('results/draws.jsonl')), previous.drawsSha256)
const bytes = read('vectors.json')
const features = readFeatures(bytes, previous.featuresSha256)
assert.equal(features.kind, 'research')
assert.equal(features.manifestSha256, sha256(read('manifest.json')))
const inputs = JSON.parse(bytes).rows
assert.equal(inputs.length, lock.length)
const species = new Map()
for (const [index, entry] of lock.entries()) {
  const row = inputs[index]
  if (!species.has(entry.taxon)) species.set(entry.taxon, row.label)
  assert.equal(row.label, species.get(entry.taxon))
  assert.equal(row.id, String(entry.observation))
  assert.equal(row.group, row.id)
  assert.equal(row.imageId, String(entry.photo))
  assert.equal(row.sha256, entry.sha256)
  assert.equal(row.split, entry.split)
}

const { report, records, queryIds } = allocationStudy(features.rows)
assert.deepEqual(queryIds, previous.queryIds)
// Reproduce the original 3-shot selections AND ranks, not just their mean.
const baseline = original.filter(r => r.shots === 3 && r.condition === 'external')
const checked = new Set()
for (const row of baseline) {
  const { uniform } = records[row.draw].arms
  assert.deepEqual(row.supportIds, uniform.ids)
  assert.deepEqual(row.ranks, uniform.ranks[row.head])
  checked.add(row.draw + '/' + row.head)
}
assert.equal(checked.size, 150)

const trace = records.map(row => JSON.stringify(row)).join('\n') + '\n'
const summary = {
  ...report, snapshotSha256, modelRevision: features.encoder.revision,
  runtime: process.version, evaluatorSha256: previous.sourceSha256,
  policySha256: sha256(readFileSync(new URL('../src/allocation.mjs', import.meta.url))),
}
mkdirSync(output, { mode: 0o700 })
const save = (name, text) => writeFileSync(join(output, name), text, { mode: 0o600, flag: 'wx' })
save('draws.jsonl', trace)
save('summary.json', JSON.stringify(summary, null, 2) + '\n')
save('inputs.json', JSON.stringify({ queryIds, featuresSha256: previous.featuresSha256,
  drawsSha256: sha256(trace) }, null, 2) + '\n')
console.log('Verified 150 uniform selection and rank comparisons.')
console.log('PUBLIC_ALLOCATION', JSON.stringify(summary))
