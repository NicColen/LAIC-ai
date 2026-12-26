const heads = [
  { id: 'cl2n', name: 'CL2N', color: '#2556b0', dash: 'none', mark: '<circle r="8" fill="white"/>' },
  { id: 'cosine', name: 'Cosine', color: '#b9470d', dash: '10 6', mark: '<rect x="-4" y="-4" width="8" height="8" fill="white"/>' },
  { id: 'linear', name: 'Linear', color: '#007461', dash: '2 6', mark: '<path d="M0 -4 4 0 0 4 -4 0Z" stroke="none"/>' },
]

/** Draw mean recall on a linear shot axis. Keep coincident curves distinguishable. */
export function figure({ settings: { shots, draws }, curve, benchmark }) {
  if (!Number.isSafeInteger(draws) || draws < 1 || shots.length < 2 ||
      shots.some((s, i) => !Number.isSafeInteger(s) || s <= (shots[i - 1] ?? 0))) {
    throw new RangeError('Expected positive draws and increasing shot counts')
  }
  const x = s => 84 + 660 * (s - shots[0]) / (shots.at(-1) - shots[0])
  const series = heads.map(head => {
    const values = shots.map(s => {
      const rows = curve.filter(row => row.head === head.id && row.shots === s)
      const value = rows[0]?.macroRecall
      if (rows.length !== 1 || !Number.isFinite(value) || value < 0 || value > 1) {
        throw new RangeError(`Expected one recall fraction for ${head.id} at ${s} shots`)
      }
      return value
    })
    return { ...head, values }
  })
  // The three methods often overlap. Pad to the next 5 pp tick on either side.
  const values = series.flatMap(h => h.values)
  const low = Math.max(0, 5 * Math.floor(20 * Math.min(...values)) - 5)
  const high = Math.min(100, 5 * Math.ceil(20 * Math.max(...values)) + 5)
  const y = recall => +(394 - 250 * (100 * recall - low) / (high - low)).toFixed(2)
  const step = 5 * Math.ceil((high - low) / 30)
  const ticks = []
  for (let p = low; p <= high; p += step) ticks.push(p)
  const line = (head, points) =>
    `<polyline points="${points}" fill="none" stroke="${head.color}" stroke-width="3" stroke-dasharray="${head.dash}" stroke-linecap="round" stroke-linejoin="round"/>`
  const marker = (head, cx, cy) =>
    `<g transform="translate(${cx} ${cy})" fill="${head.color}" stroke="${head.color}" stroke-width="2.5">${head.mark}</g>`
  const note = benchmark === 'waterbirds-v1'
    ? 'Frozen BioCLIP 2 · 6 waterbird species · 48 held-out iNaturalist photos'
    : 'Synthetic vectors only · No field images or BioCLIP 2 inference'
  const summary = series.map(h =>
    `${h.name}: ${h.values.map(v => (100 * v).toFixed(1) + '%').join(', ')}.`).join(' ')

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 480" width="800" height="480" role="img" aria-labelledby="title desc">
  <title id="title">External-only macro recall by shots per species</title>
  <desc id="desc">${note}. Mean over ${draws} draws at ${shots.join(', ')} shots per species, respectively. ${summary}</desc>
  <rect width="800" height="480" fill="#fff"/>
  <g font-family="Arial, Helvetica, sans-serif" fill="#172f43" font-size="17">
    <text x="30" y="40" font-size="26" font-weight="700">External-only macro recall</text>
    <text x="770" y="39" text-anchor="end" fill="#435c70">Mean over ${draws} draws</text>
    <text x="30" y="68" fill="#435c70">${note}</text>
    ${series.map((h, i) => `<g transform="translate(${84 + 240 * i} 103)">
      ${line(h, '0,0 58,0')}${marker(h, 29, 0)}<text x="72" y="6" font-weight="600">${h.name}</text>
    </g>`).join('\n    ')}
    ${ticks.map(p => `<g transform="translate(0 ${y(p / 100)})">
      <path d="M84 0H744" stroke="${p === 0 ? '#8ba0b1' : '#dbe3ea'}"/>
      <text x="62" y="6" text-anchor="end" fill="#435c70">${p}%</text>
    </g>`).join('\n    ')}
    ${shots.map(s => `<path d="M${x(s)} 144V394" stroke="#e4ebef"/>
    <text x="${x(s)}" y="425" text-anchor="middle">${s}</text>`).join('\n    ')}
    <text x="414" y="460" text-anchor="middle" font-weight="600">Shots per species</text>
    ${series.map(h => line(h, h.values.map((v, i) => `${x(shots[i])},${y(v)}`).join(' '))).join('\n    ')}
    ${series.flatMap(h => h.values.map((v, i) => marker(h, x(shots[i]), y(v)))).join('\n    ')}
  </g>
</svg>\n`
}
