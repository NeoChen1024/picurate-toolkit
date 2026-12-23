# TODO

## Other

* [ ] Store a mean-centered copy or normalized embeddings to make thresholds model-independent? (`calibrate` measures
  the scale per model for now.)
* [ ] Train a custom model for anime image comparison, and later anime semantic search? Notes in
  [training-clip.md](training-clip.md), scripts under `src/clip_training`.
* [ ] Second search route for natural-language queries: index the collection with
  [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (text, image and interleaved inputs in one
  768-dimensional space, kept at full size; bf16 only in PyTorch because fp16 gives NaN) beside the tag-trained
  SigLIP2 index, which stays the route for booru vocabulary (characters, artists, series). Decide with a zero-shot
  check on the pack's holdout first. The native CPU engine in [cpu-engine.md](cpu-engine.md) already runs both models.
