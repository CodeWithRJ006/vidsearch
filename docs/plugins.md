# Write your own plugin

VidSearch is built around small registries in `vidsearch/registry.py` and modular CLI flags in `vidsearch/cli_flags/`. You can add a new component without touching core pipeline code.

## Extension points

VidSearch has four extension points:

| Extension point | Base class | Decorator | Registry table |
|---|---|---|---|
| Frame extractor | `vidsearch.extractors.base.Extractor` | `@register_extractor(name)` | `EXTRACTORS` |
| Embedding encoder | `vidsearch.encoders.base.Encoder` | `@register_encoder(name)` | `ENCODERS` |
| Vector index backend | `vidsearch.indexes.base.Index` | `@register_index(name)` | `INDEXES` |
| CLI flags | Module in `vidsearch/cli_flags/` | `register(index, search)` | `register_all()` |

Each `@register_*` decorator registers your class under `name` (raising `ValueError` if `name` is already registered). External plugins are used through the Python API (`VidSearch(encoder=..., index=..., extractor=...)`) after an explicit `import`; the `vidsearch` CLI does not import external modules, so it can only use a plugin if its module is already imported when the CLI runs. See the [Command-line reference](cli/index.md) for all built-in options.

---

## Base classes and decorators

### Extractor

Subclass `vidsearch.extractors.base.Extractor` and implement `frames(self, path: str)`:

```python
from typing import Iterator, Tuple
from PIL import Image
from vidsearch.extractors.base import Extractor
from vidsearch.registry import register_extractor

@register_extractor("my_extractor")
class MyExtractor(Extractor):
    def frames(self, path: str) -> Iterator[Tuple[float, Image.Image]]:
        """Yield (timestamp_seconds, PIL.Image.Image)."""
        ...
```

### Encoder

Subclass `vidsearch.encoders.base.Encoder`, set `dim: int`, and implement `encode_images` and `encode_text` returning L2-normalized `float32` NumPy arrays of shape `(N, dim)`:

```python
from typing import List
import numpy as np
from PIL import Image
from vidsearch.encoders.base import Encoder
from vidsearch.registry import register_encoder

@register_encoder("my_encoder")
class MyEncoder(Encoder):
    dim: int = 8

    def encode_images(self, images: List[Image.Image]) -> np.ndarray:
        """Return float32 array of shape (N, dim), L2-normalized."""
        ...

    def encode_text(self, texts: List[str]) -> np.ndarray:
        """Return float32 array of shape (N, dim), L2-normalized."""
        ...
```

### Index

Subclass `vidsearch.indexes.base.Index` and implement `add`, `search`, `save`, and `load`:

```python
from typing import List, Tuple
import numpy as np
from vidsearch.indexes.base import Index
from vidsearch.registry import register_index

@register_index("my_index")
class MyIndex(Index):
    def add(self, vectors: np.ndarray, metas: List[dict]) -> None: ...
    def search(self, query: np.ndarray, k: int) -> List[Tuple[float, dict]]: ...
    def save(self, path: str) -> None: ...

    @classmethod
    def load(cls, path: str) -> "Index": ...
```

---

## CLI flags (`vidsearch/cli_flags/`)

CLI flags are **not** defined in `cli.py`. Each feature owns a module in `vidsearch/cli_flags/` exposing:

- `ORDER` (int): controls where the flags appear in `--help` (lower comes first; defaults to `100`).
- `register(index, search) -> None`: adds arguments to the `index` and `search` `argparse` subparsers.

`vidsearch.cli_flags.register_all(index, search)` discovers every non-underscore module in `vidsearch/cli_flags/` using `pkgutil.iter_modules` and calls `mod.register(index, search)` in `ORDER` order. In `vidsearch/cli.py`, the parsed `argparse` namespace `a` is read where the command runs and passed to `VidSearch(...)` (for example, `encoder=a.encoder, encoder_kw=kw` for built-in encoder flags; custom flags are only forwarded if `cli.py` reads them):

```python
# vidsearch/cli_flags/my_plugin_flags.py
ORDER = 55


def register(index, search) -> None:
    index.add_argument("--my-plugin-opt", default="fast", help="Option for my plugin.")
    search.add_argument("--my-plugin-opt", default="fast", help="Option for my plugin.")
```

Confirm your flag appears in `--help`:

```bash
vidsearch index --help
vidsearch search --help
```

---

## Making an external plugin load

`@register_*` decorators only run when Python imports the module containing them. If a plugin module is never imported, the registry stays empty and `VidSearch(...)` raises `KeyError: Unknown '...'`.

Import your plugin module **before** constructing `VidSearch(...)`:

```python
import my_plugin  # runs @register_encoder("toy_offline")
from vidsearch import VidSearch

vs = VidSearch(encoder="toy_offline", index="numpy")
```

> **Note on the CLI:** `vidsearch/cli.py` does not import external modules, so `vidsearch index --encoder toy_offline` will not find an unimported external plugin. External plugins are intended to be used via the Python API after an explicit `import`.

---

## Minimal offline working example

Save this toy encoder in `my_plugin.py` (class definition only, no top-level demo code). It maps mean pixel color and text bytes into an 8-dimensional L2-normalized vector, requiring no network, no model download, and no GPU:

```python
# my_plugin.py
from typing import List
import numpy as np
from PIL import Image

from vidsearch.encoders.base import Encoder
from vidsearch.registry import register_encoder


@register_encoder("toy_offline")
class ToyOfflineEncoder(Encoder):
    dim: int = 8

    def _norm(self, vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs / norms).astype(np.float32)

    def encode_images(self, images: List[Image.Image]) -> np.ndarray:
        rows = []
        for img in images:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32)
            v = np.zeros(self.dim, dtype=np.float32)
            v[:3] = arr.mean(axis=(0, 1)) / 255.0
            rows.append(v)
        return self._norm(np.stack(rows))

    def encode_text(self, texts: List[str]) -> np.ndarray:
        rows = []
        for text in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for i, b in enumerate(text.encode("utf-8")):
                v[i % self.dim] += b / 255.0
            rows.append(v)
        return self._norm(np.stack(rows))
```

Then run it from `demo.py`:

```python
# demo.py
import my_plugin  # registers "toy_offline"
from PIL import Image
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.registry import ENCODERS, get

encoder = get(ENCODERS, "toy_offline")
index = NumpyIndex()
vecs = encoder.encode_images([Image.new("RGB", (8, 8), color=(255, 0, 0))])
index.add(vecs, [{"path": "red.mp4", "t": 0.0}])
hits = index.search(encoder.encode_text(["red"]), k=1)
assert len(hits) == 1 and hits[0][1]["path"] == "red.mp4"
```

---

## Testing your plugin offline

Write a `pytest` test that imports your plugin, encodes synthetic `PIL.Image` frames, and queries `NumpyIndex`:

```python
import my_plugin  # registers "toy_offline"
from PIL import Image
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.registry import ENCODERS, get


def test_toy_encoder_offline():
    encoder = get(ENCODERS, "toy_offline")
    index = NumpyIndex()
    img = Image.new("RGB", (8, 8), color=(0, 128, 255))
    vecs = encoder.encode_images([img])
    assert vecs.shape == (1, encoder.dim)
    index.add(vecs, [{"path": "clip.mp4", "t": 1.5}])
    hits = index.search(encoder.encode_text(["blue"]), k=1)
    assert len(hits) == 1
    assert hits[0][1]["path"] == "clip.mp4"
```
