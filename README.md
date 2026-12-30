# GreySeal: encrypted photos that survive the JPEG recompression of photo platforms

Code for the paper *GreySeal: Bit-Exact Authenticated Encryption of Photos That Survives Platform JPEG Recompression* by Furqan Ahmad.

The repository has two parts:

1. **An attack on BCH25**, the image encryption scheme of Boldyreva, Cheng and Hussein (Asiacrypt 2025). Our rebuild (`bch25.py`) follows their released code. Edits of the uploaded ciphertext (a dark box, a word, a pasted patch, a changed receipt total) pass its CLIP check in many cases.
2. **GreySeal**, a scheme that writes only grey 2x2 cells (`greyseal.py`). The exact mode sends an AVIF file sealed with AES-256-GCM and RS(255,223); the receiver gets the exact file or a rejection. The tolerant mode sends the encrypted pixel values with exact tags on keyed block values and shows where a photo was changed.

## Install

```
python -m pip install numpy scipy pillow cryptography reedsolo jpeglib scikit-image scikit-learn matplotlib torch open_clip_torch huggingface_hub
```

Pillow must be built with AVIF support (Pillow 11.2 or later wheels include it). Times in the paper were measured on one CPU core.

## Data

`imgs/` holds the 24 Kodak photos and five USC-SIPI colour images. The COCO photos used in the attack are not included; download them with

```
python 00_get_coco.py coco
export COCO_DIR=coco/images/val2017
```

## Scripts (run in this order)

| Script | What it does | Paper |
|---|---|---|
| `00_get_coco.py` | downloads the COCO sample (200 photos used) | Section 4 |
| `01_channel.py` | change of grey and colour cells after one recompression | Table 2, Fig. 4 |
| `02_attack.py` | forged edits against BCH25 (229 photos, 50 receipts) | raw data for Table 1 |
| `03_quality.py` | quality of the decrypted photo, all schemes, q = 85 to 60 | Table 3 |
| `03b_low_quality.py` | both GreySeal modes on harsh platforms, q = 55 to 30 | Table 4 |
| `04_integrity.py` | forged edits against both GreySeal modes, step sizes, single-block model | raw data for Tables 5, 6 and Fig. 8 |
| `05_security.py` | entropy, chi-square, correlation, key sensitivity, NPCR/UACI, special images | Tables 9, 12, 14 |
| `06_speed.py` | time on one core | Table 15 |
| `07_attack_report.py` | table and figure of the attack | Table 1, Fig. 2 |
| `08_integrity_report.py` | tables and figure of the integrity tests | Tables 5, 6, Fig. 8 |
| `09_examples.py` | carriers, tamper map, histograms | Figs. 5, 7, 9 |
| `10_real_platform.py` | test on a real platform: make carriers, upload, download, check | Section 9 |
| `11_quality_figure.py` | quality and acceptance against platform quality | Fig. 6 |
| `12_special_figure.py` | special images and their carriers | Fig. 11 |
| `13_corr_figure.py` | neighbouring values before and after encryption | Fig. 10 |

Helper modules: `common.py` (images, measures, tables), `channel.py` (platform model), `bch25.py` (rebuild of BCH25), `greyseal.py` (our scheme), `receipts.py` (synthetic receipts).

Tables are written to `tables/`, figures to `figs/` (PDF and 600 dpi PNG), and the numbers quoted in the text to `nums/`.

## Testing a real platform

```
python 10_real_platform.py make carriers
# upload carriers/*.png to the platform, download them again into downloaded/ (keep the file names)
python 10_real_platform.py check carriers downloaded
```

## Licence

MIT. The Kodak and USC-SIPI images keep their own terms of use.
