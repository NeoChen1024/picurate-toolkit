# TODO

## Deduplication

* [ ] On CUDA in FP16, the embedding of a file depends on the size of the batch that encodes it. The measurements
  are in [dedupe.md](dedupe.md#options-worth-knowing). Two encodings of one file can be more than the default
  threshold 0.1 apart. In direct probes, batch sizes 1, 2, 3, 5, 9 and 17 disagree with 16, while 6, 7 and 10 to 15
  agree with 16; at batch size 5, file order also moved 66 of 660 files. A file meets another batch size in the last
  batch of a run, in a small later update, and with `-b`. The cause is not known, and the rule that separates the
  batch sizes is not known. First find the cause. Then test a fix and measure the distances again. Possible fixes are
  a padded incomplete batch and FP32 for an incomplete batch (`--dtype fp32` is available as a full-run workaround).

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
