# TSEaw Conversion Note

This note records the weight-transfer idea used in the thesis experiment.

TSEaw follows the Tiled Squeeze-and-Excite paper: the excitation MLP weights from an SE model are reused in the corresponding TSE block, while the squeeze operation changes from full-map global average pooling to tile-wise average pooling.

## Method

- Copy all non-attention weights unchanged.
- Copy SE excitation weights into the TSE excitation block unchanged.
- Change only the squeeze region:
  - SE: global average pooling over the full `13 x 13` feature map.
  - TSE7xW: non-overlapping tile average pooling with `tile_h=7` and full feature-map width.

## Verified Tensor Mappings

```text
se_map.22.fc.0.weight -> tse_map.22.fc.0.weight
se_map.22.fc.0.bias   -> tse_map.22.fc.0.bias
se_map.22.fc.2.weight -> tse_map.22.fc.2.weight
se_map.22.fc.2.bias   -> tse_map.22.fc.2.bias

fuse_se.fc.0.weight -> fuse_tse.fc.0.weight
fuse_se.fc.0.bias   -> fuse_tse.fc.0.bias
fuse_se.fc.2.weight -> fuse_tse.fc.2.weight
fuse_se.fc.2.bias   -> fuse_tse.fc.2.bias
```

All listed tensor-copy checks had maximum absolute difference `0.0` in the local experiment.

The converted checkpoints and board-ready binary weights are not included in this public source release.
