# Frozen BioCLIP 2 · v0.2 pilot

[Project overview](../README.md) · [Few-shot protocol](protocol.md)

This pilot asks whether the entire experiment can be repeated from a verified feature cache. It uses the real frozen [Imageomics BioCLIP 2 checkpoint](https://huggingface.co/imageomics/bioclip-2/tree/2957b322090f9cb17ae72c71981c7218a28d81e0) on **generated geometric images**. The example tests software and supplies no evidence about species recognition. The original [v0.1 vector demonstration](../src/run.mjs) still runs offline without Python or weights.

## Quick start

From the repository root use Python 3.12, Node.js 22 or 24, and a CPU. The example needs room for a 1.71 GB checkpoint, dependencies and several GB of working memory. It requires no credentials. Use a fresh environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
# On Linux, install the CPU wheels first. On macOS, skip this line.
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r bioclip/requirements.txt
python -m pip check
python -m bioclip fetch checkpoints/bioclip2.safetensors
python -m bioclip.smoke checkpoints/bioclip2.safetensors
```

The smoke test makes 24 external supports, two local supports and eight queries across four shape labels. It runs cold and warm extraction, then sends both bundles through the same Node classifiers and compares the outputs byte for byte. Temporary inputs and results are removed. The downloaded weights stay local. The [CI workflow](../.github/workflows/features.yml) limits this large download to the initial development branch's pull request and manual runs.

## Keep the intermediate files

Use a fresh working directory for each experiment. Times go to the console separately from the reproducible outputs.

```sh
python -m bioclip demo runs/v02/images
python -m bioclip extract runs/v02/images/manifest.json \
  --checkpoint checkpoints/bioclip2.safetensors --cache runs/v02/cache \
  --out runs/v02/features.json > runs/v02/extraction.json
digest=$(python -c 'import json; print(json.load(open("runs/v02/extraction.json"))["sha256"])')
node src/evaluate.mjs --features runs/v02/features.json --sha256 "$digest" \
  --draws 2 --seed 42 --out runs/v02/results
```

Repeat extraction with the same inputs and a new output filename to check cache hits. A warm run still verifies the current input bytes, decoded crops, checkpoint and cached vectors. It skips the model load on a complete hit. The evaluator alone needs only Node, the bundle and its trusted extraction digest. Preserve the digest separately from editable files. A checksum establishes byte identity. Source permissions, quality and authenticity require independent evidence.

Each evaluation produces `summary.json` and `draws.jsonl`. The report identifies the feature and manifest digests, recipe, runtime, code digest, support choices by draw in the companion file, query order, learning curves and paired comparisons. Keep these files private for research inputs. No telemetry or automatic uploads are built into either CLI.

## How features are made

1. [Preflight](../bioclip/features.py) reads the entire manifest before opening crops. It rejects test rows, mixed partitions, repeated IDs, duplicate crops, shared originals across groups and unsupported labels. The next pass checks the image bytes, applies EXIF orientation, converts to RGB and checks for repeated decoded pixels.
2. [Verify the checkpoint](../bioclip/encoder.py) against its fixed byte length and [SHA-256](https://huggingface.co/imageomics/bioclip-2/blob/2957b322090f9cb17ae72c71981c7218a28d81e0/open_clip_model.safetensors). Only the explicit fetch command downloads weights. Extraction loads the local safetensors file with Hub access disabled.
3. Use the [OpenCLIP ViT-L/14 implementation](https://github.com/mlfoundations/open_clip/blob/v3.3.0/src/open_clip/model_configs/ViT-L-14.json) and [Imageomics preprocessing settings](https://huggingface.co/imageomics/bioclip-2/blob/2957b322090f9cb17ae72c71981c7218a28d81e0/open_clip_config.json). Resize the short side to 224 with bicubic interpolation, center crop and normalize. Run the visual tower on the CPU in FP32 evaluation and inference mode with gradients disabled. L2-normalize each 768-dimensional output.
4. Cache one vector per crop using a key derived from its bytes, revision and extraction recipe. The recipe covers weights, transformations, implementation, runtime packages, platform and batch size. Label or split metadata is always taken from the newly verified manifest. A corrupt entry stops the run. Use a new cache directory to rebuild. Cache and bundle creation use atomic hard links on a local filesystem.
5. [Evaluate](../src/evaluate.mjs) the checked vectors with the existing nested 1/2/3/5-shot sampler and support-only fitting. Each draw fits all three heads by default. Use `--heads cl2n,cosine` for a lighter CPU run or `--heads cl2n` for the primary comparison alone. The default of one draw is for inspection. Preselect a draw budget such as 50 for an exploratory study. A pool without local support has no paired comparison.

## Manifest for a future approved cohort

The generated `manifest.json` is a working example. Use `format` equal to `laic-ai/crops-v1`, `kind` equal to `synthetic` or `research`, and a `rows` array. All nine fields below are required nonempty strings.

| Field | Meaning |
| --- | --- |
| `id` | Unique crop ID |
| `imageId` | Original image ID shared across views of that original |
| `revision` | Crop or annotation revision for cache invalidation |
| `label` | Stable class identifier |
| `group` | Encounter or linked observation group assigned before sampling |
| `split` | `support` for fitting or `query` for held-out validation |
| `source` | `external` or `local` for support, always `local` for queries |
| `path` | Relative path to one pre-cropped PNG or JPEG inside the manifest directory |
| `sha256` | Lowercase digest of the crop file bytes |

This fixed-panel pilot requires at least two labels and five distinct external support groups per label. Local support is optional. A larger upstream inventory can include classes outside the pilot. Document coverage and the selection rule before fitting. Never silently discard unsupported queries.

This input contract does not implement a field data release or determine who may use an image. Require independent consent and rights checks, review decisions, current revisions, near-duplicate grouping and survey separation upstream. Never map a protected test image to a query. Stop using a bundle if its source permissions change. Use private storage outside the checkout for all field data, features, model outputs and identifiers.

## Verification

```sh
node --test
python -m unittest discover -v -s test
```

The Python unit tests need only Pillow and use an injected stand-in to isolate cache behavior. The real smoke test above exercises the actual visual encoder. Both operate on generated inputs. Differences across hardware or library builds can affect floating-point output. Byte equality here refers to replay from the same cache and runtime.
