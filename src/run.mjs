import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseArgs } from 'node:util'
import { syntheticData } from './data.mjs'
import { experiment } from './experiment.mjs'
import { figure } from './figure.mjs'

const usage = 'node src/run.mjs [--seed 42] [--draws 50] [--out NEW_DIRECTORY]'
const pct = x => (100 * x).toFixed(2) + '%'
const sha256 = text => createHash('sha256').update(text).digest('hex')
const json = value => JSON.stringify(value, null, 2) + '\n'

function sourceDigest() {
  const files = ['data', 'sample', 'heads', 'metrics', 'experiment', 'figure', 'run']
  return sha256(JSON.stringify(files.map(name => {
    const path = new URL('./' + name + '.mjs', import.meta.url)
    return [name, readFileSync(path, 'utf8').replaceAll('\r\n', '\n')]
  })))
}

function run() {
  const { values } = parseArgs({ options: {
    seed: { type: 'string', default: '42' },
    draws: { type: 'string', default: '50' },
    out: { type: 'string' },
    help: { type: 'boolean', short: 'h' },
  } })
  if (values.help) return console.log(usage)
  if (![values.seed, values.draws].every(s => /^\d+$/.test(s))) {
    throw new Error('Use decimal integers for seed and draws')
  }

  const rows = syntheticData()
  const { report, records } = experiment(rows, { seed: Number(values.seed), draws: Number(values.draws) })
  const fixture = json(rows)
  const draws = records.map(r => JSON.stringify(r)).join('\n') + '\n'
  const result = {
    format: 'laic-ai/synthetic-v0.1',
    runtime: process.version,
    sourceSha256: sourceDigest(),
    fixtureSha256: sha256(fixture),
    drawsSha256: sha256(draws),
    ...report,
  }
  if (values.out !== undefined) {
    // Use a new directory so a previous run cannot be overwritten by accident.
    const artifacts = {
      'fixture.json': fixture, 'draws.jsonl': draws,
      'summary.json': json(result), 'curve.svg': figure(report),
    }
    mkdirSync(values.out)
    for (const [name, text] of Object.entries(artifacts)) {
      writeFileSync(join(values.out, name), text, { flag: 'wx' })
    }
  }
  console.log('LAIC-ai v0.1 | SYNTHETIC vectors only | no BioCLIP 2 inference')
  console.log(report.labels.length + ' classes, ' + report.queryIds.length + ' queries, ' +
    report.settings.draws + ' draws, seed ' + report.settings.seed)
  console.log('\nExternal support    Top-1    Top-3    Macro recall    SD (pp)    Unique sets')
  for (const row of report.curve) {
    console.log(row.head.padEnd(8), row.shots + '-shot  ', pct(row.top1).padStart(7),
      pct(row.top3).padStart(7), pct(row.macroRecall).padStart(12),
      (100 * row.macroRecallSD).toFixed(2).padStart(10), String(row.distinctSupports).padStart(10))
  }
  const primary = report.comparisons.find(r => r.head === report.settings.primary.head &&
    r.shots === report.settings.primary.shots)
  const delta = primary.affected.delta.mean * 100
  console.log('\n5-shot CL2N, swap minus external, affected macro recall: ' +
    (delta > 0 ? '+' : '') + delta.toFixed(2) + ' pp')
  if (values.out !== undefined) console.log('Saved synthetic run to ' + values.out)
}

try {
  run()
} catch (error) {
  console.error(error.message)
  process.exitCode = 1
}
