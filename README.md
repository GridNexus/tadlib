# TADLib

## Pretrained Weights

The pretrained CSCAN_Mamba weights are available on ModelScope:

- [CSCAN_Mamba weights](https://www.modelscope.cn/models/nohi191212/CSCAN_Mamba/files)

Download the checkpoint files and place them under `weights/`. For the
`cscan_mamba2_4019` checkpoint, use the following path:

```bash
weights/cscan_mamba2_4019_0.6353.pth
```

Example:

```bash
torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    tadlib/test.py \
    --config configs/temp/cscan/cscan_mamba2_4019.yaml \
    --ckpt weights/cscan_mamba2_4019_0.6353.pth
```
