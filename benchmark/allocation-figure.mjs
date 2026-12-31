import { readFileSync } from 'node:fs'

function comparison(report) {
  const { uniform, targeted, diverse } = report.byHead.cl2n
  const names = {
    'Ardea herodias': 'Great Blue Heron', 'Ardea alba': 'Great Egret',
    'Butorides virescens': 'Green Heron', 'Egretta thula': 'Snowy Egret',
    'Anas platyrhynchos': 'Mallard', 'Branta canadensis': 'Canada Goose',
  }
  const rows = Object.keys(names).map(label => ({
    name: names[label], base: uniform.perSpecies[label],
    delta: [targeted, diverse].map(a => 100 * (a.perSpecies[label] - uniform.perSpecies[label])),
  })).sort((a, b) => a.base - b.base)
  rows.push({ name: 'Mean recall', base: uniform.recall,
    delta: [targeted, diverse].map(a => 100 * a.vsUniform.gain) })
  const limit = Math.max(2, Math.ceil(Math.max(...rows.flatMap(r => r.delta.map(Math.abs)))))
  const zero = [455, 723]
  const fmt = n => (n > 1e-9 ? '+' : n < -1e-9 ? '−' : '') + Math.abs(n).toFixed(2)
  function bar(delta, i) {
    const width = 79 * Math.abs(delta) / limit
    const x = zero[i] - (delta < 0 ? width : 0)
    const color = delta < 0 ? '#b3481d' : '#00736b'
    return `<rect x="${x}" y="-7" width="${width}" height="14" rx="2" fill="${color}"/>
      <text x="${zero[i] + 156}" y="6" text-anchor="end">${fmt(delta)}</text>`
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" width="920" height="460" viewBox="0 0 920 460" role="img" aria-labelledby="title desc">
    <title id="title">What changed when six slots were reassigned?</title>
    <desc id="desc">CL2N recall changes from uniform in percentage points. ${rows.map(r =>
      r.name + ' targeted ' + fmt(r.delta[0]) + ', diverse ' + fmt(r.delta[1])).join('. ')}.</desc>
    <rect width="920" height="460" fill="white"/>
    <g font-family="Arial, Helvetica, sans-serif" fill="#183348" font-size="17">
      <text x="24" y="36" font-weight="700" font-size="25">What changed when six slots were reassigned?</text>
      <text x="24" y="67" fill="#496379">CL2N · ${report.budget} training images · ${report.draws} paired draws · changes from uniform in percentage points</text>
      <g font-weight="700" fill="#28475c">
        <text x="24" y="111">Species</text>
        <text x="300" y="111" text-anchor="end">Uniform</text>
        <text x="455" y="111" text-anchor="middle">Targeted</text>
        <text x="723" y="111" text-anchor="middle">Diverse</text>
      </g>
      <rect x="8" y="390" width="904" height="50" fill="#edf4f8" rx="6"/>
      ${zero.map(x => `<path d="M${x} 126V436" stroke="#92a8b5" stroke-width="1.5"/>`).join('')}
      ${rows.map((r, i) => `<g transform="translate(0 ${150 + 44*i})" font-weight="${i === 6 ? '700' : '400'}">
        <text x="24" y="6">${r.name}</text>
        <text x="300" y="6" text-anchor="end">${(100*r.base).toFixed(2)}%</text>
        ${r.delta.map(bar).join('')}
      </g>`).join('\n')}
    </g>
  </svg>\n`
}

const path = process.argv[2] || new URL('./allocation-results.json', import.meta.url)
process.stdout.write(comparison(JSON.parse(readFileSync(path, 'utf8'))))
