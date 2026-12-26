import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseArgs } from 'node:util'
import { experiment } from './experiment.mjs'
import { readFeatures, sha256 } from './features.mjs'

function main() {
  const { values } = parseArgs({ options: {
    features: { type: 'string' }, sha256: { type: 'string' }, out: { type: 'string' },
    draws: { type: 'string', default: '1' }, seed: { type: 'string', default: '42' },
    heads: { type: 'string', default: 'cl2n,cosine,linear' }, help: { type: 'boolean', short: 'h' },
  } })
  const usage = 'node src/evaluate.mjs --features FILE --sha256 DIGEST --out NEW_DIR ' +
    '[--draws 1] [--seed 42] [--heads cl2n,cosine,linear]'
  if (values.help) return console.log(usage)
  if (!values.features || !values.out || !values.sha256 ||
      ![values.seed, values.draws].every(s => /^\d+$/.test(s))) throw new Error(usage)

  const { rows, ...metadata } = readFeatures(readFileSync(values.features), values.sha256)
  const options = { seed: Number(values.seed), draws: Number(values.draws), heads: values.heads.split(',') }
  const start = performance.now()
  const { report, records } = experiment(rows, options)
  const seconds = (performance.now() - start) / 1000
  const draws = records.map(record => JSON.stringify(record)).join('\n') + '\n'
  const sources = ['data', 'heads', 'metrics', 'sample', 'features', 'experiment', 'evaluate']
  const sourceSha256 = sha256(JSON.stringify(sources.map(name =>
    [name, readFileSync(new URL('./' + name + '.mjs', import.meta.url), 'utf8').replaceAll('\r\n', '\n')])))
  const summary = {
    format: 'laic-ai/frozen-report-v1', ...metadata, runtime: process.version,
    featuresSha256: values.sha256, sourceSha256, drawsSha256: sha256(draws), ...report,
  }
  mkdirSync(values.out, { mode: 0o700 })
  const write = (file, text) => writeFileSync(join(values.out, file), text, { flag: 'wx', mode: 0o600 })
  write('draws.jsonl', draws)
  write('summary.json', JSON.stringify(summary, null, 2) + '\n')
  console.log('Frozen BioCLIP 2 | ' + metadata.kind.toUpperCase() + ' | ' +
    report.labels.length + ' classes | ' + report.queryIds.length + ' queries')
  for (const r of report.curve) {
    console.log(r.head, r.shots + '-shot macro recall', (r.macroRecall * 100).toFixed(2) + '%')
  }
  const primary = report.comparisons.find(p => p.head === 'cl2n' && p.shots === 5)
  if (primary?.affected.delta) {
    console.log('5-shot CL2N swap minus external, affected macro recall (pp)',
      (primary.affected.delta.mean * 100).toFixed(2))
  } else console.log('No estimable five-shot CL2N replacement contrast.')
  console.log('Sampling, fitting and scoring seconds:', seconds.toFixed(3))
}

try {
  main()
} catch (error) {
  console.error(error.message)
  process.exitCode = 1
}
