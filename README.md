# YOLOv2 SE/TSE KV260 HLS Experiments

This repository contains a cleaned public version of undergraduate thesis experiments for comparing Squeeze-and-Excitation (SE) and Tiled Squeeze-and-Excitation (TSE) attention modules in an HLS-based YOLOv2 FPGA accelerator on KV260.

The goal is not to present a new object detector. The repository is organized as an experimental platform for checking whether TSE can reduce on-chip feature-buffer pressure relative to SE while preserving detection behavior under the same YOLOv2/KV260 workflow.

## Contents

- `projects/se_streambuf/`: YOLOv2 backbone-SE full-map stream-buffer implementation.
- `projects/tse7xw_streambuf/`: YOLOv2 backbone-TSE7xW tile stream-buffer implementation.
- `training/`: public training configuration files for the final TSE7xW v12 run.
- `docs/`: notes, training-method summary, TSEaw note, and selected result summaries.

Large artifacts are intentionally excluded:

- COCO images and annotations
- PyTorch checkpoints and exported weights
- INT16 binary weights
- Vivado/Vitis build directories
- bitstreams, hardware packages, logs, and generated reports
- school thesis documents and private notes

## Experimental Summary

The main hardware comparison uses the same YOLOv2 insertion point after backbone layer 22.

| Model | Buffer strategy | BRAM Tile | WNS | Power |
|---|---|---:|---:|---:|
| Backbone-SE | Full-map stream-buffer | 144/144 | 0.156 ns | 3.614 W |
| Backbone-TSE7xW | Tile stream-buffer | 96.5/144 | 0.168 ns | 3.505 W |

Selected KV260 50-image validation summaries:

| Model | AP | AP50 | Mean inference |
|---|---:|---:|---:|
| Baseline YOLOv2 | 0.2600 | 0.5288 | 4754.23 ms |
| Backbone-SE stream-buffer | 0.2350 | 0.4865 | 6915.57 ms |
| Final TSE7xW v12 calibrated | 0.2803 | 0.5137 | 6999.91 ms |

These values are from a small fixed COCO val2017 subset used for board-level validation, not a full COCO benchmark.

## Notes on TSE7xW

In the public TSE configuration, `tile_h=7` and `tile_w=0`. Here `tile_w=0` is a sentinel value that resolves to full feature-map width in code, not a zero-width tile. For a `13 x 13` feature map, TSE7xW uses two vertical tiles: `7 x 13` and `6 x 13`.

## Attribution

This work is based on an existing YOLOv2 HLS/KV260 accelerator codebase and YOLOv2/Darknet-related components. See `LICENSE` and `NOTICE.md` for attribution and license notes.

The TSE experiment is motivated by:

Niv Vosco, Alon Shenkler, and Mark Grobman, "Tiled Squeeze-and-Excite: Channel Attention With Local Spatial Context."

## Reproducibility Status

This is a cleaned source release. It keeps code, configuration, and result summaries, but it does not include all external data, checkpoints, generated bitstreams, or board-ready binary weights. Re-running the complete flow requires reconstructing those artifacts from the documented training/export/HLS flow.
