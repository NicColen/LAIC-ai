import { createHash } from 'node:crypto'

// Sort by a deterministic pseudo-random key. Adding another view to a burst
// can change its chosen view, but cannot move that group up in the draw.
function shuffled(items, context, key) {
  return items.map(item => ({
    item,
    order: createHash('sha256').update(JSON.stringify([...context, key(item)])).digest('hex'),
  })).sort((a, b) => a.order < b.order ? -1 : a.order > b.order ? 1 : 0)
    .map(entry => entry.item)
}

function observations(rows, context, limit) {
  const groups = Map.groupBy(rows, row => row.group)
  return shuffled([...groups.keys()], [...context, 'group'], group => group)
    .slice(0, limit)
    .map(group => shuffled(groups.get(group), [...context, 'view', group], row => row.id)[0])
}

// The caller validates all rows before passing only support rows here.
export function drawSupport(support, seed, draw, maxShots) {
  if (support.some(row => row.split !== 'support')) throw new Error('Support rows only')
  const byLabel = Map.groupBy(support, row => row.label)
  return [...byLabel.keys()].sort().map(label => {
    const pool = byLabel.get(label)
    const choose = (source, k) => observations(pool.filter(row => row.source === source),
      [seed, draw, label, source], k)
    const external = choose('external', maxShots)
    if (external.length < maxShots) throw new Error('Insufficient external groups for ' + label)
    return { label, external, local: choose('local', 1)[0] }
  })
}

export function selectSupport(plan, shots, swap = false) {
  return plan.flatMap(({ external, local }) => {
    if (!Number.isInteger(shots) || shots < 1 || shots > external.length) {
      throw new Error('Invalid shot budget')
    }
    const selected = external.slice(0, shots)
    if (swap && local) selected[shots - 1] = local
    return selected
  })
}
