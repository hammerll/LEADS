# LEADS Source Code

LEADS is a text-conditioned 3D segmentation model built on nnU-Net.
This directory contains its network, training, validation, data loading,
and inference source code.

## Code structure

- `dynamic-network-architectures/dynamic_network_architectures/architectures/LEADS.py`: main network.
- `dynamic-network-architectures/dynamic_network_architectures/building_blocks/`: image and text encoders, decoder, and cross-modal attention.
- `nnunetv2/training/dataloading/data_loader_3d.py`: image/report loading, report structuring, and tokenization.
- `nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py`: training and validation.
- `nnunetv2/training/nnUNetTrainer/nnUNetTrainer_groupLR.py`: separate learning rates for parameter groups.
- `nnunetv2/run/run_training.py`: training entry point.
- `nnunetv2/inference/predict_from_raw_data.py`: inference pipeline.

## Dependencies and configuration

The code is based on nnU-Net v2.5.1 and Python 3.9+. Main dependencies include
PyTorch, Transformers, Accelerate, MONAI, NumPy, pandas, openpyxl, SimpleITK,
einops, ftfy, and regex, together with nnU-Net dependencies.

This directory contains selected project modules. Running training or inference
requires the complete project environment with the supporting nnU-Net modules,
matching preprocessing plans, image/report data, and pretrained models.
It is not a standalone installable distribution.

Set the text model and report table locations before use:

```bash
export NNUNET_TEXT_MODEL_PATH=./models/Llama-3.1-8B
export NNUNET_REPORT_PATH=./reports.xlsx
```

The report table must contain `ID` and `Report` columns.
The network class is `dynamic_network_architectures.architectures.LEADS.PlainConvUNet`.

## License

Apache License 2.0. See `LICENSE`. The implementation builds on nnU-Net and
dynamic-network-architectures.

## Citation

Yang, L. (2026). LEADS: core source code (Version 1.0.0) [Software]. Zenodo.
[https://doi.org/10.5281/zenodo.25124086](https://doi.org/10.5281/zenodo.25124086)

This DOI identifies the archived `v1.0.0` source-code release. The `main` branch
may contain later documentation updates.
