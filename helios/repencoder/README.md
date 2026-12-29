# RepEncoder

Self-contained latent-to-latent 3D representation path used by Helios memory4.

```text
source9 standardized Wan latent
  -> input_layer
  -> dino_tail (blocks 2..23; latent_cls_token/latent_register_tokens)
  -> vggt posed representation aggregation
  -> repfeature target Plucker alignment (blocks 1..10)
  -> output_layer Conv3D
  -> memory4 standardized Wan latent at current slots 2/4/6/8
```

Inference imports only `helios.repencoder`. The old frozen v4 runtime and its
official/Stage1/ridge/Stage2/step5000 files are export-time lineage inputs and
are not runtime dependencies of the self-contained checkpoint.

`RepEncoder.from_pretrained()` requires one `model.safetensors` plus the small
`config.json` and `manifest.json` sidecars and verifies SHA256 and every tensor
dtype strictly. All 438 reachable LoRA branches remain internal FP32 low-rank
branches. DINO/VGGT/RepFeature dense parameters stay BF16; the input layer,
latent boundary tokens, and output layer stay FP32. This is one checkpoint and
one model API, but it deliberately preserves the original computation order
because dense LoRA merging changes BF16 rounding. The online memory provider
casts `memory4` once to the Helios latent dtype after rendering.
