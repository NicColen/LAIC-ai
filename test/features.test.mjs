import test from 'node:test'
import assert from 'node:assert/strict'
import { readFeatures, sha256 } from '../src/features.mjs'
import { experiment } from '../src/experiment.mjs'

function fixture() {
  const encoder = {
    model: 'imageomics/bioclip-2', revision: '2957b322090f9cb17ae72c71981c7218a28d81e0',
    checkpointSha256: 'b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef',
    architecture: 'ViT-L-14', dimension: 768, precision: 'fp32', device: 'cpu',
    implementation: sha256('encoder'), loader: sha256('loader'),
    preprocessing: 'exif-rgb-shortest-bicubic-224-center-crop-l2-v1',
    mean: [0.48145466, 0.4578275, 0.40821073], std: [0.26862954, 0.26130258, 0.27577711],
  }
  const rows = Array.from({ length: 12 }, (_, i) => ({
    id: 'row' + i, imageId: 'img' + i, revision: '1', sha256: sha256('crop' + i),
    label: i % 2 ? 'A' : 'B', split: i < 10 ? 'support' : 'query',
    group: 'g' + i, source: i < 10 ? 'external' : 'local',
    vector: Array.from({ length: 768 }, (_, d) => Number(d === i % 2)),
  }))
  return { format: 'laic-ai/features-v1', kind: 'synthetic', manifestSha256: sha256('rows'), encoder, rows }
}

const read = doc => readFeatures(JSON.stringify(doc), sha256(JSON.stringify(doc)))

test('external-only pools have a learning curve and no fabricated local effect', () => {
  const { rows } = read(fixture())
  const { report } = experiment(rows, { draws: 1, heads: ['cl2n'] })
  assert.equal(report.settings.primary, null)
  assert.deepEqual(report.comparisons, [])
  assert.equal(report.curve.length, 4)
  assert.ok(report.curve.every(r => r.top1 === 1))
  for (const heads of [[], ['bogus'], ['cl2n', 'cl2n']]) {
    assert.throws(() => experiment(rows, { heads }), /classifiers/)
  }
})

test('features require the extraction digest, pinned encoder, normalized vectors and clean splits', () => {
  assert.throws(() => readFeatures(JSON.stringify(fixture()), sha256('different')), /SHA-256/)
  for (const mutate of [
    d => { d.encoder.revision = 'main' },
    d => { d.encoder.mean[0] = 0 },
    d => { d.rows[0].vector[0] = 2 },
    d => { d.rows[0].split = 'test' },
    d => { d.rows.at(-1).imageId = d.rows[0].imageId },
    d => { d.rows.at(-1).sha256 = d.rows[0].sha256 },
    d => { d.rows.at(-1).group = d.rows[0].group },
  ]) {
    const doc = fixture()
    mutate(doc)
    assert.throws(() => read(doc))
  }
})
