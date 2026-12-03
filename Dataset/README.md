# Supplied dataset snapshot

All 81 CSV files from the supplied Dataset directory are preserved here. The complete 12,081-file snapshot, totaling 10,030,086,780 bytes before packaging, is available in the repository's `dataset-v1` release.

- `benign_apks/`: 12,000 supplied APK files, available in the release archives.
- `benign_manifest.csv`: supplied benign metadata.
- `malware_manifest.csv`: 25,000 metadata rows; no corresponding malware APK binaries were present in the supplied snapshot.
- `family_counts.csv`: family counts.
- `malware_families/`: 78 family directories with one `samples.csv` each.

The release `dataset-files.jsonl` records original relative path, bytes, SHA-256 and archive membership. Extract all independent parts into a single parent directory to restore the original Dataset tree. No original dataset file was modified or filtered during packaging.

These input manifests are not certified final train/validation/test partitions. Review the metadata requirements in `docs/DATA.md` and the fixed-split checks before using them for an experiment. APKs have not been installed, launched or analyzed as part of publication.

The code MIT license does not grant additional rights to redistribute or use third-party APKs. Upstream APK rights and original data-source terms remain applicable.
