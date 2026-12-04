# Supplied dataset snapshot

All 81 CSV files from the supplied Dataset directory are preserved here. The complete 12,081-file snapshot, totaling 10,030,086,780 bytes before packaging, is available in the repository's `dataset-v1` release.

- `benign_apks/`: 12,000 supplied APK files, available in the release archives.
- `benign_manifest.csv`: supplied benign metadata.
- `malware_manifest.csv`: 25,000 metadata rows. Due to the security risks associated with malware distribution, malicious APK files are not included in this public release. To request access to the original malware APK samples, please contact the author at [zxj@cwxu.edu.cn](mailto:zxj@cwxu.edu.cn) and describe your intended use.
- `family_counts.csv`: family counts.
- `malware_families/`: 78 family directories with one `samples.csv` each.

The release `dataset-files.jsonl` records original relative path, bytes, SHA-256 and archive membership. Extract all independent parts into a single parent directory to restore the original Dataset tree. No original dataset file was modified or filtered during packaging.

The code MIT license does not grant additional rights to redistribute or use third-party APKs. Upstream APK rights and original data-source terms remain applicable.
