# SADG: Android Malware Detection

Research code for sensitivity-guided, dual-granularity Android malware detection, with independent AppDNA, CorDroid, AndroAnalyzer, ISCMVD and ACE baseline implementations.

## Source code

The Python package, configurations, tests and detailed method documentation are included in this repository. See [source documentation](SOURCE_README.md) for installation and usage, and [external baseline implementation mapping](docs/EXTERNAL_BASELINES.md) for required resources and declared adaptations.

The latest external-baseline additions were checked statically only. They were not run, and this publication does not certify numerical reproduction of the manuscript's results. Raw APKs are not executed by the static-analysis pipeline.

## Dataset download

The complete contents of the supplied `Dataset` directory are distributed as independent ZIP assets in the [dataset release](https://github.com/zhuxuejin/sadg-android-malware-detection/releases/tag/dataset-v1). Download every `dataset-part-*.zip` and extract them into the same parent directory; each archive contains paths beginning with `Dataset/`. The result restores the original directory structure. Individual files are not split across archives.

`Dataset/` in Git contains all CSV metadata tables. The release additionally contains the APK files, a per-file SHA-256 inventory, archive sizes and checksums. Verify the archive checksums against `SHA256SUMS.txt` before extraction. Git cloning alone does not download the APK release assets.

The supplied snapshot contains 12,000 APK files under `Dataset/benign_apks`, three top-level CSV manifests/count tables, and 78 malware-family CSV tables. The malware manifest records 25,000 entries. Due to the security risks associated with malware distribution, malicious APK files are not included in this public release. To request access to the original malware APK samples, please contact the author at [zxj@cwxu.edu.cn](mailto:zxj@cwxu.edu.cn) and describe your intended use.

Dataset labels and provenance are inherited from the supplied manifests. APKs retain their respective upstream rights; the repository's MIT license applies to this project's code and does not relicense third-party APKs. See [dataset snapshot notes](Dataset/README.md).

## License

Project code: [MIT](LICENSE). The bundled CamoDroid API resource includes its own [MIT notice](sadg/external/androanalyzer_assets/LICENSE-CamoDroid.txt). External dependencies and pretrained models retain their own licenses.
