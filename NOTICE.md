# Notice

This repository is a cleaned public release of thesis experiment code for YOLOv2 SE/TSE attention evaluation on KV260.

## Upstream Components

The YOLOv2 implementation and related model logic are derived from YOLOv2/Darknet-style code and an existing HLS-based YOLOv2 FPGA accelerator project used as the experimental baseline.

Original YOLOv2 reference:

- Joseph Redmon and Ali Farhadi, "YOLO9000: Better, Faster, Stronger"
- Darknet / YOLO project: https://pjreddie.com/darknet/yolo/

STB image headers are included under their original permissive licensing terms.

## Local Modifications

The public release keeps the thesis experiment modifications related to:

- backbone-SE insertion after YOLOv2 layer 22
- SE full-map stream-buffer hardware implementation
- backbone-TSE7xW insertion after YOLOv2 layer 22
- TSE tile stream-buffer hardware implementation
- selected training/export/quantization configuration files
- selected board-level result summaries

## Excluded Artifacts

The following artifacts are intentionally not included:

- datasets
- trained model checkpoints
- exported or quantized binary weights
- Vivado/Vitis generated projects
- bitstreams and board deployment packages
- private thesis-management documents
- local absolute-path work logs that are not needed for public source release

If future releases include trained weights or bitstreams, they should be attached separately as release assets with clear license and provenance notes.
