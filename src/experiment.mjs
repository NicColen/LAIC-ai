import { validateData } from './data.mjs'
import { fitHead, HEADS } from './heads.mjs'
import { summarizeCurve, summarizePairs } from './metrics.mjs'
import { drawSupport, selectSupport } from './sample.mjs'

const shots = [1, 2, 3, 5]

export function experiment(rows, { seed = 42, draws = 50, heads = HEADS } = {}) {
  if (!Number.isSafeInteger(seed) || seed < 0 ||
      !Number.isSafeInteger(draws) || draws < 1 || draws > 1000) {
    throw new RangeError('Expected a nonnegative integer seed and 1–1000 draws')
  }
  if (!Array.isArray(heads) || !heads.length || heads.some(head => !HEADS.includes(head)) ||
      new Set(heads).size !== heads.length) throw new Error('Choose distinct supported classifiers')
  validateData(rows, Math.max(...shots))
  const support = rows.filter(row => row.split === 'support')
  const queries = rows.filter(row => row.split === 'query')
    .sort((a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0)
  const labels = [...new Set(support.map(row => row.label))].sort()
  const affected = new Set(support.filter(row => row.source === 'local').map(row => row.label))
  const pairedShots = affected.size ? [2, 5] : []
  const records = []

  function score(selected, draw, k, condition) {
    const supportIds = selected.map(row => row.id)
    for (const head of heads) {
      const model = fitHead(head, selected)
      const ranks = queries.map(row => model.rank(row.vector).indexOf(row.label) + 1)
      records.push({ draw, shots: k, condition, head, supportIds, ranks })
    }
  }

  for (let draw = 0; draw < draws; draw++) {
    const plan = drawSupport(support, seed, draw, Math.max(...shots))
    for (const k of shots) {
      score(selectSupport(plan, k), draw, k, 'external')
      if (pairedShots.includes(k)) score(selectSupport(plan, k, true), draw, k, 'swap')
    }
  }

  const curve = []
  const comparisons = []
  for (const head of heads) {
    for (const k of shots) {
      const selected = records.filter(r => r.head === head && r.shots === k)
      const base = selected.filter(r => r.condition === 'external')
      curve.push({ head, shots: k, ...summarizeCurve(queries, base) })
      if (pairedShots.includes(k)) {
        const swaps = selected.filter(r => r.condition === 'swap')
        const pairs = base.map(record => [record, swaps[record.draw]])
        comparisons.push({ head, shots: k, ...summarizePairs(queries, pairs, affected) })
      }
    }
  }
  const report = {
    settings: { seed, draws, shots: [...shots], pairedShots: [...pairedShots], heads: [...heads],
      primary: heads.includes('cl2n') && affected.size ? { head: 'cl2n', shots: 5, metric: 'affected.delta.mean' } : null },
    labels,
    replacementLabels: [...affected].sort(),
    queryIds: queries.map(q => q.id),
    curve,
    comparisons,
  }
  return { report, records }
}
