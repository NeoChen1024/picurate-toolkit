"""Qt-free culling query criteria and on-demand text/image query encoders."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import PIL.Image

from ..common.images import ALPHA_BG_GREY128, load_canonical_rgb
from ..common.native_client import (
    ENV_NATIVE_ENDPOINT,
    ENV_NATIVE_MODEL_DIR,
    SIGLIP_API_MODEL,
)
from ..common.native_client import SIGLIP_IMAGE_TOWER as IMAGE_TOWER
from ..common.native_client import NativeDaemonClient, base_tower_name, is_native_model_id
from ..dedupe.db_store import ModelMismatchError

DEFAULT_THRESHOLDS = {"image": 0.90, "text": 0.12}
SLIDER_RANGES = {"image": (0.5, 1.0), "text": (-0.05, 0.30), "tag": (0.0, 1.0)}
MANUAL_REASON = "culling: picked by hand"


def _load_example(path: str) -> PIL.Image.Image:
    """An example image decoded like the images behind the stored embeddings: EXIF-oriented RGB, transparency on
    grey, first frame. Taken from ``common.images`` so that this module loads no Qt."""
    return load_canonical_rgb(path, background=ALPHA_BG_GREY128)


@dataclass(eq=False)
class Criterion:
    """One example image, text query, or tag condition. Supports optional ``negated`` (NOT)."""

    kind: str  # "image", "text", "tag"
    label: str
    threshold: float
    vector: np.ndarray | None = None
    tag: int | None = None
    floor: float = 0.0
    scores: np.ndarray | None = field(default=None, repr=False)
    enabled: bool = True
    negated: bool = False

    def describe(self) -> str:
        prefix = "NOT " if self.negated else ""
        if self.kind == "text":
            return f'{prefix}text "{self.label}" >= {self.threshold:.3f}'
        if self.kind == "image":
            return f"{prefix}like {self.label} >= {self.threshold:.3f}"
        return f"{prefix}tag {self.label} >= {self.threshold:.2f}"

    def matches(self) -> np.ndarray:
        assert self.scores is not None
        with np.errstate(invalid="ignore"):
            raw = self.scores >= self.threshold
            if self.negated:
                return (~raw) & ~np.isnan(self.scores)
            return raw


class QueryEncoders:
    """Encodes query texts and external example images on demand (PyTorch, in-process native mmap, or daemon)."""

    def __init__(
        self,
        model_id: str,
        *,
        native_model_dir: str | None = None,
        native_isa: str = "auto",
        native_endpoint: str | None = None,
    ):
        if native_model_dir and native_endpoint:
            raise ValueError("Specify only one of native_model_dir or native_endpoint")
        self.model_id = model_id
        self.native_model_dir = native_model_dir
        self.native_isa = native_isa
        self.native_endpoint = native_endpoint
        self.text = None
        self.image = None
        self._native: NativeDaemonClient | None = None
        self._local_native = None

    @property
    def device(self) -> str:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def _client(self) -> NativeDaemonClient:
        assert self.native_endpoint is not None
        if self._native is None:
            self._native = NativeDaemonClient(self.native_endpoint)
        return self._native

    def _local_encoder(self, *, require_image: bool):
        if self._local_native is None:
            assert self.native_model_dir is not None
            import picurate_native

            _, _, seq_str = self.model_id.partition("@")
            seq_len = int(seq_str) if seq_str else 1024
            engine = picurate_native.NativeSiglip2(self.native_model_dir, seq_len=seq_len, ram=False, isa=self.native_isa)
            if is_native_model_id(self.model_id):
                if engine.model_id != self.model_id:
                    raise ModelMismatchError(
                        f"The native model directory identifies as {engine.model_id}, the database as {self.model_id}"
                    )
            elif base_tower_name(self.model_id) != IMAGE_TOWER:
                raise ModelMismatchError(f"The native model directory serves {IMAGE_TOWER}, the database uses {self.model_id}")
            self._local_native = engine
        if require_image and not self._local_native.image_supported:
            raise ModelMismatchError(
                f"Native model directory {self.native_model_dir} is text-only; external example images need full SigLIP2 weights"
            )
        return self._local_native

    def encode_text(self, text: str) -> np.ndarray:
        if self.native_model_dir:
            return self._local_encoder(require_image=False).encode_texts([text], normalize=False)[0]
        if self.native_endpoint:
            return self._client().encode_texts([text], model=SIGLIP_API_MODEL, normalize=False)[0]
        if self.text is None:
            import torch

            from ..common.siglip_text import load_text_encoder

            cuda = self.device == "cuda"
            self.text = load_text_encoder(device=self.device, dtype=torch.float16 if cuda else torch.float32)
        return self.text.encode([text])[0].numpy()

    def encode_image(self, path: str) -> np.ndarray:
        if self.native_model_dir:
            engine = self._local_encoder(require_image=True)
            rgb = _load_example(path)
            return engine.encode_rgb_images([(rgb.width, rgb.height, rgb.tobytes())], normalize=False)[0]
        if self.native_endpoint:
            if self.image is None:
                from ..dedupe.encoder import NativeImageEncoder

                _, _, seq_str = self.model_id.partition("@")
                kwargs = {"seq_len": int(seq_str)} if seq_str else {}
                encoder = NativeImageEncoder(self.native_endpoint, **kwargs)
                if is_native_model_id(self.model_id):
                    if encoder.model_id != self.model_id:
                        encoder.close()
                        raise ModelMismatchError(
                            f"The native daemon identifies as {encoder.model_id}, the database as {self.model_id}"
                        )
                elif base_tower_name(self.model_id) != IMAGE_TOWER:
                    encoder.close()
                    raise ModelMismatchError(f"The native daemon serves {IMAGE_TOWER}, the database uses {self.model_id}")
                self.image = encoder
            return self.image.encode_pil_images([_load_example(path)])[0]

        if is_native_model_id(self.model_id):
            raise ModelMismatchError(
                f"Database {self.model_id} was encoded with picurate-cpu; configure --native-model-dir "
                f"(or {ENV_NATIVE_MODEL_DIR}) or --native-endpoint (or {ENV_NATIVE_ENDPOINT}) "
                "to encode external example images with the matching native backend"
            )
        if self.image is None:
            from ..dedupe.encoder import CLIPImageEncoder

            name, _, seq_len = self.model_id.partition("@")
            kwargs = {"seq_len": int(seq_len)} if seq_len else {}
            encoder = CLIPImageEncoder(name, self.device, **kwargs)
            if encoder.model_id != self.model_id:
                raise ModelMismatchError(f"The encoder identifies as {encoder.model_id}, the database as {self.model_id}")
            self.image = encoder
        return self.image.encode_pil_images([_load_example(path)])[0]

    def close(self) -> None:
        if self.image is not None:
            self.image.close()
            self.image = None
        if self._native is not None:
            self._native.close()
            self._native = None
        self._local_native = None
