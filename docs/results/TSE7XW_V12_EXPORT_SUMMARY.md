# TSE7xW v12 Export Summary

This sanitized summary records the final v12 export flow without local absolute paths or binary artifacts.

## Source Model

- architecture: `backbone_tse7xw`
- insertion point: after YOLOv2 backbone layer 22
- tile configuration: `tile_h=7`, `tile_w=full width`
- best epoch: 6
- selection metric: AP50
- best AP50: `0.44501223461702466`

## Export Steps

1. Verified that the selected checkpoint contains TSE tensors.
2. Exported folded convolution parameters and TSE parameters.
3. Generated board fp32/int16 weight blobs.
4. Generated YOLOv2 reordered weights using `yolov2_backbone_tse.cfg`.
5. Built a board-ready weight package for KV260 testing.

The exported model files, INT16 binary weights, and board-ready package are not included in this public source release.
