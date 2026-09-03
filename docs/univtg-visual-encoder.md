# Frozen UniVTG visual temporal encoder

Stage 2 head format 28 replaces the randomly initialized temporal Transformer for
Depth, Depth_Color, IR, and Thermal with the video branch of the official
[UniVTG](https://github.com/showlab/UniVTG) CLIP-B/32 checkpoint pretrained on 4M temporal
annotations. Sensor branches are unchanged.

Install the public checkpoint locally:

```powershell
.\.venv\Scripts\python.exe scripts\setup_univtg.py
```

The integration preserves the released checkpoint contract:

- 512-D visual window feature plus normalized start/end endpoint features;
- released 514→512→512 video projector and video token-type embedding;
- normalized sine positions;
- four post-norm encoder layers, width 512, eight heads, FFN width 1024, GELU;
- official checkpoint size 151,708,299 bytes and SHA-256
  `a424606712954c445d006754f49c8728870f76d274cf8f30dc6d37783586afff`.

One encoder instance is shared across the four visual modalities but processes each timeline
independently, so windows exchange temporal information without mixing modalities. The module is
kept in evaluation mode, all parameters have `requires_grad=False`, and its weights are excluded
from optimizer groups and saved head states. Four trainable 512→256 output adapters feed the
existing shared query decoder. The cached InternVideo2 window features do not need regeneration,
but all older heads must be retrained.

Kaggle publishing includes the official checkpoint once as `univtg_model_best.ckpt`; each fold head
stores the encoder contract rather than another copy of the frozen tensors.
