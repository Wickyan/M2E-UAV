# M²E-UAV

Primary-method source for **M²E-Point** and the **C2 → TGR → P20-E** enhancement chain.

## Dataset

[M2E-UAV on Baidu Netdisk](https://pan.baidu.com/s/1CsPrAitWLNpupteBDDn3-g?pwd=incr)

Extraction code: `incr`.

## Setup

Python 3.10 or newer. Install PyTorch for your environment, then:

```bash
python -m pip install -r requirements.txt
python -m m2e_point.smoke_test
```

The smoke check uses synthetic CPU inputs.

## Code

| File | Contents |
| --- | --- |
| `m2e_point/model.py` | M²E-Point; optional global IMU FiLM block |
| `m2e_point/sampling.py` | Label-free event sampling |
| `m2e_point/dataset.py` | Primary full-packet time normalization |
| `m2e_point/scorer.py` | Foreground histogram scorer |
| `m2e_point/spatial.py` | Dual-scale C2 context |
| `m2e_point/temporal.py` | TGR candidate features and selection |
| `m2e_point/refiner.py` | P20-E proposal-edge refinement |
| `m2e_point/losses_and_metrics.py` | Loss and detection metrics |

The primary setup uses 8,192 event points, a 16 × 9 spatial grid, eight
temporal bins and separate polarities. C2 uses 2-pixel and 4-pixel full-packet
histograms while preserving sampled indices.

Checkpoints and datasets are distributed separately.

Code license: [Apache-2.0](LICENSE).
