import test from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { fitHead } from '../src/heads.mjs'
import { figure } from '../src/figure.mjs'

const cli = fileURLToPath(new URL('../src/run.mjs', import.meta.url))
const run = (...args) => spawnSync(process.execPath, [cli, ...args], { encoding: 'utf8' })
const hash = text => createHash('sha256').update(text).digest('hex')

test('default CLI reproduces the synthetic figure and a replayable run', t => {
  const dir = mkdtempSync(join(tmpdir(), 'laic-test-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const target = join(dir, 'run')
  const result = run('--out', target)
  assert.equal(result.status, 0, result.stderr)
  assert.match(result.stdout, /SYNTHETIC/)
  const read = file => readFileSync(join(target, file), 'utf8')
  const summary = JSON.parse(read('summary.json'))
  assert.equal(summary.format, 'laic-ai/synthetic-v0.1')
  assert.equal(summary.runtime, process.version)
  assert.match(summary.sourceSha256, /^[a-f0-9]{64}$/)
  assert.equal(summary.fixtureSha256, hash(read('fixture.json')))
  assert.equal(summary.drawsSha256, hash(read('draws.jsonl')))
  assert.equal(summary.settings.seed, 42)
  assert.equal(summary.settings.draws, 50)
  assert.equal(summary.curve.length, 12)
  assert.equal(summary.comparisons.length, 6)
  assert.ok(summary.curve.every(row => row.distinctSupports === 50))

  const rows = new Map(JSON.parse(read('fixture.json')).map(row => [row.id, row]))
  const draws = read('draws.jsonl').trim().split('\n').map(line => JSON.parse(line))
  assert.equal(draws.length, 900)
  for (const record of draws.filter(r => r.draw === 17)) {
    const head = fitHead(record.head, record.supportIds.map(id => rows.get(id)))
    const replay = summary.queryIds.map(id => {
      const query = rows.get(id)
      return head.rank(query.vector).indexOf(query.label) + 1
    })
    assert.deepEqual(replay, record.ranks)
  }

  const primary = summary.comparisons.find(c => c.shots === 5 && c.head === 'cl2n')
  assert.equal(primary.affected.count, 36)
  assert.ok(Math.abs(primary.affected.delta.mean - (-0.00338095238095238)) < 1e-12)
  assert.ok(primary.surveys.some(s => s.omitted.delta.mean > 0))
  assert.ok(primary.surveys.some(s => s.omitted.delta.mean < 0))
  const expected = readFileSync(new URL('../examples/curve.svg', import.meta.url), 'utf8')
  assert.equal(read('curve.svg'), expected.replaceAll('\r\n', '\n'))
  assert.equal(figure(summary), read('curve.svg'))
  assert.throws(() => figure({ ...summary, curve: summary.curve.slice(1) }), /recall/)
  assert.notEqual(run('--draws', '1', '--out', target).status, 0)
  assert.equal(summary.drawsSha256, hash(read('draws.jsonl')))
})

test('CLI accepts decimal controls, rejects malformed flags and exposes no data input path', () => {
  assert.equal(run('--help').status, 0)
  const valid = run('--seed', '0', '--draws', '2')
  assert.equal(valid.status, 0)
  assert.match(valid.stdout, /2 draws, seed 0/)
  for (const args of [['--seed', '1.25'], ['--draws', '0'], ['--input', 'x'], ['--out']]) {
    assert.notEqual(run(...args).status, 0)
  }
})
