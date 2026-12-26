// Invented features for exercising the sampling and evaluation code.
const labels = ['A', 'B', 'C', 'D', 'E', 'F']
const localCounts = [3, 3, 2, 2, 0, 0]
const surveys = [
  // A  B  C  D  E  F
  [5, 2, 1, 0, 1, 0],
  [4, 0, 3, 1, 0, 1],
  [2, 1, 0, 3, 2, 0],
  [0, 2, 2, 1, 1, 1],
  [4, 4, 1, 0, 2, 1],
]

function center(index, source) {
  // Each pair shares a feature. Local examples shift toward the other
  // class in the pair by different amounts and share a source feature.
  const shift = source === 'local' ? [0.55, 0.1, 0.4, 0.15, 0, 0.3][index] : 0
  const vector = Array(12).fill(0)
  vector[index] = 1 - shift
  vector[index ^ 1] = shift
  vector[6 + Math.floor(index / 2)] = 0.85
  vector[9] = source === 'local' ? 0.55 : -0.15
  return vector
}

export function syntheticData() {
  // Restart the same 32-bit generator on every call, independent of draw seeds.
  let state = 0x8ab3c42f
  function noise() {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0
    return state / 0x80000000 - 1
  }
  function jitter(base, scale) {
    return base.map(x => x + scale * (noise() + noise() + noise()))
  }

  const rows = []
  function add(label, group, split, source, vector) {
    rows.push({ id: `row-${rows.length + 1}`, label, group, split, source, vector })
  }
  let encounter = 0
  for (const [index, label] of labels.entries()) {
    for (const source of ['external', 'local']) {
      const count = source === 'external' ? 10 : localCounts[index]
      for (let i = 0; i < count; i++) {
        const group = `encounter-${++encounter}`
        const subject = jitter(center(index, source), 0.25)
        const views = [3, 1, 2, 1, 1][i % 5]
        for (let view = 0; view < views; view++) {
          add(label, group, 'support', source, jitter(subject, 0.045))
        }
      }
    }
  }

  for (const [number, counts] of surveys.entries()) {
    // Observations from the same survey have a shared environmental effect.
    const offset = jitter(Array(12).fill(0), 0.12)
    for (const [index, count] of counts.entries()) {
      const base = center(index, 'local').map((x, i) => x + offset[i])
      for (let i = 0; i < count; i++) {
        add(labels[index], `survey-${number + 1}`, 'query', 'local', jitter(base, 0.25))
      }
    }
  }
  return rows
}

const fields = ['id', 'label', 'group', 'split', 'source', 'vector']

export function validateData(rows, maxShots) {
  if (!Number.isSafeInteger(maxShots) || maxShots < 1) {
    throw new RangeError('maxShots must be a positive integer')
  }
  if (!Array.isArray(rows) || !rows.length) throw new TypeError('Expected a non-empty array of rows')
  const ids = new Set()
  const groups = new Map()
  const external = new Map()
  let dimensions
  let hasQuery = false
  for (const [i, row] of rows.entries()) {
    if (!row || typeof row !== 'object' ||
        ![Object.prototype, null].includes(Object.getPrototypeOf(row)) ||
        Reflect.ownKeys(row).length !== fields.length ||
        !fields.every(key => Object.hasOwn(row, key))) {
      throw new TypeError(`Row ${i} must be a plain object with fields ${fields.join(', ')}`)
    }
    for (const key of ['id', 'label', 'group']) {
      if (typeof row[key] !== 'string' || !row[key].trim()) {
        throw new TypeError(`Row ${i} needs a non-empty string for ${key}`)
      }
    }
    const { id, label, group, split, source, vector } = row
    if (ids.has(id)) throw new Error(`Duplicate id ${id}`)
    ids.add(id)
    if (split !== 'support' && split !== 'query') throw new Error(`Invalid split for ${id}`)
    if (source !== 'local' && source !== 'external') throw new Error(`Invalid source for ${id}`)
    if (split === 'query' && source !== 'local') throw new Error(`Query ${id} must be local`)

    const previous = groups.get(group)
    if (previous && (previous.split !== split || previous.source !== source)) {
      throw new Error(`Group ${group} crosses a split or source boundary`)
    }
    groups.set(group, { split, source })
    if (!Array.isArray(vector) || !vector.length) throw new TypeError(`Empty or invalid vector for ${id}`)
    dimensions ??= vector.length
    if (dimensions !== vector.length) throw new Error(`Vector dimension mismatch for ${id}`)
    let nonzero = false
    for (const x of vector) {
      if (!Number.isFinite(x)) throw new TypeError(`Non-finite vector entry for ${id}`)
      if (x !== 0) nonzero = true
    }
    if (!nonzero) throw new Error(`Zero vector for ${id}`)

    if (!external.has(label)) external.set(label, new Set())
    if (source === 'external') external.get(label).add(group)
    if (split === 'query') hasQuery = true
  }
  if (!hasQuery) throw new Error('At least one query row is required')
  for (const [label, support] of external) {
    if (support.size < maxShots) {
      throw new Error(`Class ${label} has ${support.size} distinct external support groups, needs ${maxShots}`)
    }
  }
}
