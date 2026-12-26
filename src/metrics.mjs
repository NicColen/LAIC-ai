export const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length

// Ranks are one-based positions of the known query labels. The query order
// stays fixed across budgets, classifiers and paired conditions.
export function metrics(queries, ranks) {
  if (!queries.length || ranks.length !== queries.length ||
      ranks.some(rank => !Number.isSafeInteger(rank) || rank < 1)) {
    throw new Error('Expected one positive rank for every query')
  }
  const hits = queries.map((row, i) => ({ ...row, correct: Number(ranks[i] === 1) }))
  const perClass = [...Map.groupBy(hits, row => row.label)].map(([label, rows]) => ({
    label, count: rows.length, correct: rows.reduce((sum, row) => sum + row.correct, 0),
  }))
  return {
    top1: mean(hits.map(row => row.correct)),
    top3: mean(ranks.map(rank => Number(rank <= 3))),
    macroRecall: mean(perClass.map(row => row.correct / row.count)),
    perClass,
  }
}

function aggregate(xs) {
  if (!xs.length) return null
  const average = mean(xs)
  return { mean: average, sd: Math.sqrt(mean(xs.map(x => (x - average) ** 2))) }
}

export function summarizeCurve(queries, records) {
  const scores = records.map(r => metrics(queries, r.ranks))
  const macro = aggregate(scores.map(s => s.macroRecall))
  return {
    top1: mean(scores.map(s => s.top1)),
    top3: mean(scores.map(s => s.top3)),
    macroRecall: macro.mean,
    macroRecallSD: macro.sd,
    distinctSupports: new Set(records.map(r => JSON.stringify(r.supportIds.toSorted()))).size,
  }
}

// Average the within-draw contrasts. Only classes with queries in both
// conditions enter a macro average, including after dropping one survey.
export function summarizePairs(queries, pairs, affected) {
  const labels = [...new Set(queries.map(q => q.label))].sort()
  function contrast(keep) {
    const indices = queries.flatMap((q, i) => keep(q) ? [i] : [])
    const rows = indices.map(i => queries[i])
    const byLabel = Map.groupBy(indices, i => queries[i].label)
    const selected = [...byLabel.keys()].filter(label => affected.has(label))
    const recall = (record, label) => mean(byLabel.get(label).map(i => Number(record.ranks[i] === 1)))
    const macro = record => mean(selected.map(label => recall(record, label)))
    return {
      labels: selected.length,
      count: rows.filter(q => affected.has(q.label)).length,
      missing: labels.filter(label => affected.has(label) && !byLabel.has(label)),
      delta: selected.length ? aggregate(pairs.map(([base, swap]) => macro(swap) - macro(base))) : null,
    }
  }
  const perClass = labels.map(label => {
    const indices = queries.flatMap((q, i) => q.label === label ? [i] : [])
    const correct = record => indices.filter(i => record.ranks[i] === 1).length
    const base = mean(pairs.map(pair => correct(pair[0])))
    const swap = mean(pairs.map(pair => correct(pair[1])))
    return { label, affected: affected.has(label), count: indices.length,
      baseMeanCorrect: base, swapMeanCorrect: swap, deltaRecall: (swap - base) / indices.length }
  })
  const groups = [...new Set(queries.map(q => q.group))].sort()
  return {
    affected: contrast(() => true),
    allTop1Delta: mean(pairs.map(([base, swap]) =>
      metrics(queries, swap.ranks).top1 - metrics(queries, base.ranks).top1)),
    perClass,
    surveys: groups.map(group => ({
      group, alone: contrast(q => q.group === group), omitted: contrast(q => q.group !== group),
    })),
  }
}
