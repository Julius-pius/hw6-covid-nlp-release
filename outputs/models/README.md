# outputs/models/

Model checkpoints from HuggingFace `Trainer` (one safetensors file per fold)
are **not** committed to this repository — they are large (~20 GB total) and
fully reproducible from the configs in `configs/` with `seed = 42`.

To regenerate:

```
python run_all.py --only rumor_bert rumor_bert_large sentiment_bert
```

Checkpoints will land under `outputs/models/{rumor_bert,rumor_bert_large,sentiment_bert}/`.
