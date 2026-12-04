<p align="center">
  <img src="docs/assets/sadg-logo.svg" alt="SADG — Android Malware Detection" width="420">
</p>

# Sensitivity-Aware Dual-Granularity Graph Learning for Android Malware Detection

Research code for sensitivity-guided, dual-granularity Android malware detection, with independent AppDNA, CorDroid, AndroAnalyzer, ISCMVD and ACE baseline implementations.

## Source code

The Python package, configurations, tests and detailed method documentation are included in this repository. See [source documentation](SOURCE_README.md) for installation and usage, and [external baseline implementation mapping](docs/EXTERNAL_BASELINES.md) for required resources and declared adaptations.

## Dataset download

Download the complete dataset from the [Dataset directory](Dataset/#download-the-dataset). It lists direct links to all 11 ZIP archives and instructions for restoring the original directory structure.

`Dataset/` in Git contains all CSV metadata tables. The release additionally contains the APK files, a per-file SHA-256 inventory, archive sizes and checksums. Verify the archive checksums against `SHA256SUMS.txt` before extraction. Git cloning alone does not download the APK release assets.

The supplied snapshot contains 12,000 APK files under `Dataset/benign_apks`, three top-level CSV manifests/count tables, and 78 malware-family CSV tables. The malware manifest records 25,000 entries. Due to the security risks associated with malware distribution, malicious APK files are not included in this public release. To request access to the original malware APK samples, please contact the author at [zxj@cwxu.edu.cn](mailto:zxj@cwxu.edu.cn) and describe your intended use.

Dataset labels and provenance are inherited from the supplied manifests. APKs retain their respective upstream rights; the repository's MIT license applies to this project's code and does not relicense third-party APKs. See [dataset snapshot notes](Dataset/README.md).

## License

Project code: [MIT](LICENSE). The bundled CamoDroid API resource includes its own [MIT notice](sadg/external/androanalyzer_assets/LICENSE-CamoDroid.txt). External dependencies and pretrained models retain their own licenses.
