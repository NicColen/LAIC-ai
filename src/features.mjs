import { createHash } from 'node:crypto'
import { validateData } from './data.mjs'

export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex')
const hex = s => typeof s === 'string' && /^[0-9a-f]{64}$/.test(s)

export function readFeatures(bytes, expectedDigest) {
  if (!hex(expectedDigest) || sha256(bytes) !== expectedDigest) {
    throw new Error('Expected SHA-256 from the trusted extraction run')
  }
  const doc = JSON.parse(bytes)
  const e = doc.encoder
  if (doc.format !== 'laic-ai/features-v1' || !['research', 'synthetic'].includes(doc.kind) ||
      !hex(doc.manifestSha256) || !Array.isArray(doc.rows) ||
      e?.model !== 'imageomics/bioclip-2' ||
      e.revision !== '2957b322090f9cb17ae72c71981c7218a28d81e0' ||
      e.checkpointSha256 !== 'b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef' ||
      e.architecture !== 'ViT-L-14' || e.dimension !== 768 || e.precision !== 'fp32' ||
      e.device !== 'cpu' || !hex(e.implementation) || !hex(e.loader) ||
      e.preprocessing !== 'exif-rgb-shortest-bicubic-224-center-crop-l2-v1' ||
      JSON.stringify(e.mean) !== '[0.48145466,0.4578275,0.40821073]' ||
      JSON.stringify(e.std) !== '[0.26862954,0.26130258,0.27577711]') {
    throw new Error('Unexpected encoder or feature format')
  }
  const groups = new Map()
  const crops = new Set()
  const rows = doc.rows.map(({ imageId, revision, sha256: crop, ...row }) => {
    if (![imageId, revision].every(v => typeof v === 'string' && v.trim() && v === v.trim()) ||
        !hex(crop) || crops.has(crop) || (groups.has(imageId) && groups.get(imageId) !== row.group)) {
      throw new Error('Invalid provenance, repeated crop or shared original')
    }
    groups.set(imageId, row.group)
    crops.add(crop)
    return row
  })
  validateData(rows, 5)
  for (const { vector } of rows) {
    if (vector.length !== e.dimension || Math.abs(vector.reduce((s, x) => s + x * x, 0) - 1) > 1e-5) {
      throw new Error('Expected 768-dimensional unit vectors')
    }
  }
  return { rows, kind: doc.kind, manifestSha256: doc.manifestSha256, encoder: e }
}
