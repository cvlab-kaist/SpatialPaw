# Orient Anything vision tower

`vision_tower.py` (SHA256 `ffddbfb56c65261127ad996d75b003ba8e132d8c9717c4086a7d8223f50b1af1`) comes from
SpatialVision/Orient-Anything, commit `759282c`, with local changes to inline the model identifiers and to make the
Hugging Face cache directory configurable. No architecture or weights are changed.

The GPU wrapper (`spatial_agent/gpu_models/orient_anything_model.py`) loads `Viglong/Orient-Anything`
(`croplargeEX2/dino_weight.pt`) and `facebook/dinov2-large` from the Hugging Face cache named by
`SPATIAL_AGENT_OA_CHECKPOINT_DIR` (offline). It crops the object by its mask on a white background with a 10 % margin,
resizes the long edge to 512, and reads azimuth / polar / confidence from the 722 outputs.
