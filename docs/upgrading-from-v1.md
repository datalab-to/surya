# Upgrading from Surya v1

If you have v1 code, migrate to `SuryaInferenceManager`:

```python
from PIL import Image
from surya import SuryaInferenceManager, RecognitionPredictor

manager = SuryaInferenceManager()              # auto-spawns vllm or llama-server
rec = RecognitionPredictor(manager)
predictions = rec([Image.open("page.png")])
```

What's different:
- `SuryaInferenceManager` replaces `FoundationPredictor`. The same manager instance is shared across `LayoutPredictor`, `RecognitionPredictor`, and `TableRecPredictor`.
- Output schemas return structured `blocks` (with `html`, `label`, `polygon`, `bbox`, `reading_order`, `confidence`); layout boxes include `count` (token budget estimate); table recognition returns full HTML tables (`<table>...</table>` with `colspan` / `rowspan`).
