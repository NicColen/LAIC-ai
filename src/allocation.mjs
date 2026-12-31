import { createHash } from 'node:crypto'
import { validateData } from './data.mjs'
import { fitHead, HEADS } from './heads.mjs'
import { drawSupport, selectSupport } from './sample.mjs'
import { mean, metrics } from './metrics.mjs'

export const policies = Object.freeze(['uniform', 'targeted', 'diverse'])
const sd = values => {
  const avg = mean(values)
  return Math.sqrt(mean(values.map(value => (value - avg) ** 2)))
}

// Each of the twelve initial examples is held out once. Refit the center
// and all prototypes from the other eleven each time.
function weakness(initial, seed, draw) {
  const grouped = Map.groupBy(initial, row => row.label)
  const scores = []
  for (const [label, group] of grouped) {
    let misses = 0
    const margins = []
    for (const held of group) {
      const fit = fitHead('cl2n', initial.filter(row => row.id !== held.id))
      const logits = fit.scores(held.vector)
      const k = fit.labels.indexOf(label)
      const peak = Math.max(...logits)
      misses += Number(logits.indexOf(peak) !== k)
      margins.push(logits[k] - Math.max(...logits.filter((_, i) => i !== k)))
    }
    const tie = createHash('sha256').update(JSON.stringify([seed, draw, 'tie', label])).digest('hex')
    scores.push({ label, misses, margin: mean(margins), tie })
  }
  return scores.sort((a, b) => b.misses - a.misses || a.margin - b.margin ||
    (a.tie < b.tie ? -1 : a.tie > b.tie ? 1 : 0))
}

// Inputs are normalized by the frozen encoder. Break ties by the existing
// seeded order. Maximizing nearest cosine distance minimizes maximum similarity.
export function mostDiverse(initial, candidates) {
  const similarity = (a, b) => a.vector.reduce((s, x, i) => s + x * b.vector[i], 0)
  let best
  let lowest = Infinity
  for (const candidate of candidates) {
    const nearest = Math.max(...initial.map(row => similarity(candidate, row)))
    if (nearest < lowest) {
      best = candidate
      lowest = nearest
    }
  }
  return best
}

function uneven(plan, priority) {
  return plan.flatMap(({ label, external }) => external.slice(0, priority.has(label) ? 4 : 2))
}

export function allocate(support, seed, draw) {
  if (support.length !== 48 || support.some(r => r.split !== 'support' || r.source !== 'external') ||
      new Set(support.map(r => r.group)).size !== 48) throw new Error('Expected independent public supports')
  const plan = drawSupport(support, seed, draw, 8)
  if (plan.length !== 6) throw new Error('Expected six support classes')
  const initial = selectSupport(plan, 2)
  const ranked = weakness(initial, seed, draw)
  const priority = new Set(ranked.slice(0, 3).map(r => r.label))
  const selected = {
    uniform: selectSupport(plan, 3),
    targeted: uneven(plan, priority),
    diverse: plan.flatMap(({ external }) => {
      const first = external.slice(0, 2)
      return [...first, mostDiverse(first, external.slice(2))]
    }),
  }
  return { plan, initial, ranked, selected }
}

// Enumerate the complete random-allocation control. Equal probability for
// each of the 20 ways to give three species four slots and the rest two.
export function* randomQuotaControl(plan) {
  for (let i = 0; i < 4; i++) {
    for (let j = i + 1; j < 5; j++) {
      for (let k = j + 1; k < 6; k++) {
        yield uneven(plan, new Set([plan[i].label, plan[j].label, plan[k].label]))
      }
    }
  }
}

function ranks(head, support, queries) {
  const fit = fitHead(head, support)
  return queries.map(row => 1 + fit.rank(row.vector).indexOf(row.label))
}

export function comparePaired(base, alternative) {
  if (!base.length || alternative.length !== base.length) throw new Error('Unpaired draws')
  const changes = alternative.map((value, i) => value - base[i])
  const wins = changes.filter(x => x > 1e-12).length
  const losses = changes.filter(x => x < -1e-12).length
  return { gain: mean(changes), pairedSD: sd(changes), wins, ties: changes.length - wins - losses, losses }
}

function summarize(queries, labels, draws, heads) {
  const groups = Map.groupBy(queries.map((q, i) => i), i => queries[i].label)
  const result = {}
  for (const head of heads) {
    const scores = Object.fromEntries(policies.map(name => [name, draws.map(d =>
      metrics(queries, d.arms[name].ranks[head]).macroRecall)]))
    result[head] = {}
    for (const name of policies) {
      const perQuery = queries.map((_, i) => mean(draws.map(d =>
        Number(d.arms[name].ranks[head][i] === 1))))
      const perSpecies = Object.fromEntries(labels.map(label =>
        [label, mean(groups.get(label).map(i => perQuery[i]))]))
      const summary = { recall: mean(scores[name]), sd: sd(scores[name]), perSpecies }
      if (name !== 'uniform') {
        summary.vsUniform = comparePaired(scores.uniform, scores[name])
        const changes = perQuery.map((value, i) => value - mean(draws.map(d =>
          Number(d.arms.uniform.ranks[head][i] === 1))))
        // Recompute the affected class denominator before averaging classes.
        const omitted = queries.map((_, drop) => mean(labels.map(label =>
          mean(groups.get(label).filter(i => i !== drop).map(i => changes[i])))))
        summary.vsUniform.leaveOneQueryOut = [Math.min(...omitted), Math.max(...omitted)]
      }
      result[head][name] = summary
    }
  }
  return result
}

export function allocationStudy(rows, { seed = 42, draws = 50, heads = HEADS } = {}) {
  validateData(rows, 8)
  if (!Number.isSafeInteger(draws) || draws < 1 || draws > 1000 ||
      !Number.isSafeInteger(seed) || seed < 0 || !heads.includes('cl2n') ||
      new Set(heads).size !== heads.length || heads.some(h => !HEADS.includes(h))) {
    throw new Error('Invalid experiment settings')
  }
  const support = rows.filter(r => r.split === 'support')
  const labels = [...new Set(support.map(row => row.label))].sort()
  const queries = rows.filter(r => r.split === 'query')
    .sort((a, b) => a.id < b.id ? -1 : 1)
  if (labels.length !== 6 || labels.some(l => queries.filter(r => r.label === l).length !== 8) ||
      new Set(rows.map(r => r.group)).size !== rows.length ||
      rows.some(r => Math.abs(r.vector.reduce((s, x) => s + x*x, 0) - 1) > 1e-5)) {
    throw new Error('Expected eight distinct queries per species and unit vectors')
  }

  const ids = rows => rows.map(r => r.id)
  const records = []
  for (let draw = 0; draw < draws; draw++) {
    const { plan, initial, ranked, selected } = allocate(support, seed, draw)
    const arms = {}
    for (const name of policies) {
      const picked = selected[name]
      if (new Set(ids(picked)).size !== 18 || !initial.every(row => picked.includes(row))) {
        throw new Error('Invalid allocation budget')
      }
      arms[name] = {
        ids: ids(picked),
        ranks: Object.fromEntries(heads.map(h => [h, ranks(h, picked, queries)])),
      }
    }
    const control = mean([...randomQuotaControl(plan)].map(pool =>
      metrics(queries, ranks('cl2n', pool, queries)).macroRecall))
    records.push({ draw, initial: ids(initial), ranked, arms, control })
  }
  const controlRecall = mean(records.map(d => d.control))
  const byHead = summarize(queries, labels, records, heads)
  const priorityCounts = Object.fromEntries(labels.map(label => [label,
    records.filter(d => d.ranked.slice(0, 3).some(item => item.label === label)).length]))
  const report = {
    seed, draws, budget: 18, initial: 12, supportPool: support.length, queries: queries.length,
    primary: 'cl2n', priorityCounts, allInitialCorrect: records.filter(d => !d.ranked[0].misses).length,
    byHead, controlRecall, targetingGainOverControl: byHead.cl2n.targeted.recall - controlRecall,
  }
  return { report, records, queryIds: ids(queries) }
}
