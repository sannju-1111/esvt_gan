# esvt_extensions

Code for the new components and experiments described in the revised ESVT-GAN manuscript.
Every function is tested on synthetic volumes with known answers:

```
python -m pytest esvt_extensions/tests -q
```

Requirements: `numpy`, `scipy`, `scikit-image`, `torch` (already in your environment);
`nibabel` only for reading NIfTI files in `evaluate.py`.

## Module → manuscript map

| Module | Manuscript | What it gives you |
|---|---|---|
| `degradation.py` | §4.2, §7.3 (robustness protocol) | Thick-slice simulation, modality dropout, the (2C+1)-channel Phase I conditioning tensor, and the linear-interpolation baseline |
| `losses.py` | §4.2 | Generator loss: adversarial + L1 + Sobel edge-consistency term; discriminator loss |
| `nested.py` | §4.3 | `NestedRegionHead` (ET ⊆ TC ⊆ WT by construction), `nested_loss`, `regions_to_target`, `nesting_violation` |
| `uncertainty.py` | §4.4, §6.3, §8.5 | `mc_predict` (MC dropout + flip TTA), entropy / mutual information, `uncertainty_margin`, `fixed_margin`, ECE, uncertainty-error AUROC, margin coverage |
| `adaptive.py` | §4.5 | Header-based rule that skips Phase I for complete, isotropic scans |
| `atlas.py` | §6.4 | Distance and overlap between tumour and atlas regions in SRI24 space; per-vertex distances for colouring meshes |
| `mesh.py` | §6.1, §6.5, §8.6 | Marching Cubes, Laplacian and Taubin smoothing, mesh volume, mesh-to-mesh distances, smoothing effect, STL/OBJ export |
| `metrics.py` | §5.1 | Dice, HD95 (correct definition), ASSD, NSD, sensitivity/specificity/precision, BraTS empty-mask rules, per-patient aggregation |
| `stats.py` | §7.4 | Bootstrap CIs, Wilcoxon signed-rank tests with Holm correction, stratification by tumour volume, latency benchmark |
| `evaluate.py` | Tables 5–9 | Command-line evaluation of a folder of predictions |

## Plugging the new parts into your model

**Nested output (§4.3).** Replace the final softmax layer of the Phase II WP-UNet with the nested head and
train on region targets:

```python
from esvt_extensions.nested import NestedRegionHead, nested_loss, regions_to_target

model.out = NestedRegionHead(in_channels=16)      # the channel count of your last decoder block
probs = model(x)                                   # (B, 3, D, H, W) ordered ET, TC, WT
loss = nested_loss(probs, regions_to_target(labels))
```

**Robustness training for Phase I (§4.2).** For each training volume draw a degradation and train the
generator to restore the original:

```python
from esvt_extensions.degradation import degrade
cond, interp, slice_mask, available = degrade(x, thickness=rng.choice([1, 3, 5]),
                                              drop=rng.choice([(), ("T1ce",), ("FLAIR",)]))
# generator input: cond (2C+1 channels); reconstruction target: x; baseline for Table 7: interp
```

**Uncertainty-aware margins (§4.4, §6.3).** Phase II needs dropout layers (e.g. `nn.Dropout3d(0.1)` in
the decoder) or use flip TTA only:

```python
from esvt_extensions import uncertainty as U
samples = U.mc_predict(model, x, n_samples=10, mc_dropout=True, tta=True)   # (T, B, 3, D, H, W)
s = U.summarise(samples[:, 0])                                                # per region
m = U.uncertainty_margin(s["mean"][2], spacing=(1, 1, 1), nominal=0.5, envelope=0.05)  # WT
```

**Mesh export (§6.5).**

```python
from esvt_extensions import mesh
v, f = mesh.mask_to_mesh(wt_mask, spacing=(1, 1, 1))
v = mesh.taubin_smooth(v, f, iterations=10)
mesh.save_stl("case001_WT.stl", v, f)
```

**Evaluation.**

```
python -m esvt_extensions.evaluate --pred predictions/ --ref labels/ --out results.csv --nsd-tol 1.0
```

## Choices you still need to make (and report in the paper)

* Degradation levels for training and testing (default suggestion: slice thickness 3, 5 and 7 mm;
  dropping T1ce, FLAIR, T2 or T1 one at a time).
* Number of stochastic passes T (10 is a common choice) and the envelope level α (0.05 suggested).
* Atlas region ids: read them from the label table of the SRI24 parcellation you use.
* Whether Phase I and Phase II are trained separately or jointly.
