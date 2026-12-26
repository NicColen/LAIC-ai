import { readFileSync } from 'node:fs'
import { figure } from '../src/figure.mjs'

const file = process.argv[2] || new URL('./results.json', import.meta.url)
const { draws, heads } = JSON.parse(readFileSync(file, 'utf8'))
const shots = [1, 2, 3, 5]
const curve = Object.entries(heads).flatMap(([head, results]) =>
  shots.map(k => ({ head, shots: k, macroRecall: results.curve[k].mean })))
process.stdout.write(figure({ settings: { draws, shots }, curve, benchmark: 'waterbirds-v1' }))
