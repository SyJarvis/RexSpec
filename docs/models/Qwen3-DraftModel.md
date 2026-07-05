```
Qwen3DFlashAttention
Qwen3DFlashDecoderLayer
DFlashDraftModel
推理循环
```

```
target是Qwen3-8B, 36层
draft 只有5层
它抽target的[1,9,17,25,33]这5层hidden states
concat后是5 * 4096
fc再投影回4096

target hidden states
        ↓
draft model
        ↓
draft hidden
        ↓
target.lm_head
        ↓
token logits
        ↓
CE loss
```