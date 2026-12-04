# Supplied dataset snapshot

The complete dataset contains 12,000 benign APKs and 81 CSV files (10.03 GB before packaging). You can browse the CSV files in this directory.

## Download the dataset

Download all 11 ZIP archives below and extract each one into the same parent directory. If you have cloned this repository, extract them into the repository root. The archives restore the `Dataset/` directory, including `benign_apks/`. Verify downloads with [SHA256SUMS.txt](SHA256SUMS.txt).

| ZIP archive | Files | Size (MB) |
| --- | ---: | ---: |
| [dataset-part-001.zip](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/download/dataset-v1/dataset-part-001.zip) | 1,854 | 999.6 |
| [dataset-part-002.zip](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/download/dataset-v1/dataset-part-002.zip) | 1,948 | 999.8 |
| [dataset-part-003.zip](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/download/dataset-v1/dataset-part-003.zip) | 1,926 | 999.8 |
| [dataset-part-004.zip](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/download/dataset-v1/dataset-part-004.zip) | 1,889 | 999.8 |
| [dataset-part-005.zip](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/download/dataset-v1/dataset-part-005.zip) | 1,439 | 998.0 |
| [dataset-part-006.zip](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/download/dataset-v1/dataset-part-006.zip) | 621 | 999.9 |
| [dataset-part-007.zip](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/download/dataset-v1/dataset-part-007.zip) | 572 | 999.6 |
| [dataset-part-008.zip](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/download/dataset-v1/dataset-part-008.zip) | 560 | 997.9 |
| [dataset-part-009.zip](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/download/dataset-v1/dataset-part-009.zip) | 593 | 1000.0 |
| [dataset-part-010.zip](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/download/dataset-v1/dataset-part-010.zip) | 579 | 999.0 |
| [dataset-part-011.zip](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/download/dataset-v1/dataset-part-011.zip) | 100 | 39.8 |

## Dataset contents

- `benign_apks/`: 12,000 supplied APK files, available in the release archives.
- `benign_manifest.csv`: supplied benign metadata.
- `malware_manifest.csv`: 25,000 metadata rows. Due to the security risks associated with malware distribution, malicious APK files are not included in this public release. To request access to the original malware APK samples, please contact the author at [zxj@cwxu.edu.cn](mailto:zxj@cwxu.edu.cn) and describe your intended use.
- `family_counts.csv`: family counts.
- `malware_families/`: 78 family directories with one `samples.csv` each.

The [file inventory](release-files.jsonl) lists each file’s original relative path, size in bytes, SHA-256 checksum and archive name.

The code MIT license does not grant additional rights to redistribute or use third-party APKs. Upstream APK rights and original data-source terms remain applicable.
