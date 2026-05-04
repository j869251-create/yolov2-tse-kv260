# Result Summary

This document collects the small validation summaries retained in this cleaned public release.

## Hardware Resource Comparison

| Model | BRAM Tile | LUT | FF | DSP | WNS | Power |
|---|---:|---:|---:|---:|---:|---:|
| SE full-map stream-buffer | 144/144 | 29174 | 28073 | 99 | 0.156 ns | 3.614 W |
| TSE7xW tile stream-buffer | 96.5/144 | 27672 | 26674 | 90 | 0.168 ns | 3.505 W |

## KV260 50-Image Validation

| Model | AP | AP50 | Mean inference |
|---|---:|---:|---:|
| Baseline YOLOv2 | 0.26001 | 0.52879 | 4754.23 ms |
| Backbone-SE stream-buffer | 0.23498 | 0.48653 | 6915.57 ms |
| Final TSE7xW v12 calibrated | 0.28029 | 0.51370 | 6999.91 ms |

The 50-image validation set is a fixed subset of COCO val2017 used for board-level consistency checks. These numbers should not be interpreted as full COCO benchmark results.

## Retained Machine-Readable Summaries

The `docs/results/` directory contains selected JSON summaries for:

- baseline KV260 50-image evaluation
- SE stream-buffer KV260 50-image evaluation
- final TSE7xW v12 calibrated KV260 50-image evaluation
- PyTorch v12 50-image evaluation
- activation calibration summary
- raw PyTorch/board comparison summary
