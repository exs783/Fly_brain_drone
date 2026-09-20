# Connectome / model provenance (A2)

| Item | Source | Version | License |
|---|---|---|---|
| `flyvis` package | https://github.com/TuragaLab/flyvis (PyPI) | 1.2.0 | MIT (per GitHub license API; wheel bundles no LICENSE file) |
| Connectome inside flyvis | `flyvis/connectome/fib25-fib19_v2.2.json`, averaged-filter connectome | v2.2 | see flyvis repo |
| Pretrained weights | `flyvis download-pretrained` (authors' Google Drive), checksummed sha256 (OK) | `results_pretrained_models.zip` | see flyvis repo |
| Model used | `flow/0000/000` (ensemble member 0, optic-flow task) | | |

Data lands in `brain/data/` (gitignored, ~110 MB): `FLYVIS_ROOT_DIR` is set by `brain/flyvis_encoder.py`.

**Not FlyWire.** PLAN.md calls this "FlyWire/optic-lobe", but the flyvis connectome file is named `fib25-fib19`,
i.e. it appears to come from the FlyEM FIB-25 medulla and FIB-19 lamina datasets (from the file name; not verified
against the paper). The FlyWire whole-brain graph is only needed for the D-full spike (A5), not for the D-lite
encoder built here.

Reproduce: `FLYVIS_ROOT_DIR=$PWD/brain/data .venv312/bin/flyvis download-pretrained --skip_large_files`.
