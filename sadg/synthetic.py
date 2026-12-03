"""Small generated graph fixtures for software tests, NEVER paper results."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .data import build_index, graph_from_dict


def write_synthetic_dataset(output: str | Path, count: int = 40, seed: int = 42) -> Path:
    if count < 4:
        raise ValueError("count must be >=4")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "index.jsonl").exists():
        raise FileExistsError("Output already contains a dataset; choose a new directory")
    rng = np.random.default_rng(seed)
    paths = []
    for index in range(count):
        label = index % 2
        apk_id = f"synthetic-{seed}-{index:05d}"
        n_functions = int(rng.integers(3, 7))
        function_ids = [f"Lsynthetic/app{index}/Main;->function{j}()V" for j in range(n_functions)]
        functions = []
        for j, function_id in enumerate(function_ids):
            api = ("Landroid/telephony/TelephonyManager;->getDeviceId()Ljava/lang/String;" if label
                   else "Landroid/view/View;->getId()I")
            instructions = ["const/4 v0, 0x1", f"invoke-virtual {{v1}}, {api}", "move-result-object v2"]
            if j + 1 < n_functions:
                instructions.append(f"invoke-static {{}}, {function_ids[j + 1]}")
            functions.append({"function_id": function_id,
                              "blocks": [instructions, ["if-eqz v0, :done"], ["return-void"]],
                              "edges": [[0, 1], [1, 2]], "sensitive": j == n_functions - 1})
        calls = [{"source": function_ids[j], "target": function_ids[j + 1], "count": 1}
                 for j in range(n_functions - 1)]
        # Deliberately recognizable generated identities; not claimed APK hashes.
        metadata = {"synthetic": True, "source": "generated software-test graph; not an APK",
                    "sha256": hashlib.sha256(apk_id.encode()).hexdigest(),
                    "package": f"synthetic.app{index}", "certificate": f"synthetic-certificate-{index}",
                    "timestamp": (datetime(2022, 1, 1, tzinfo=timezone.utc) + timedelta(days=index)).isoformat(),
                    "timestamp_source": "synthetic test chronology",
                    "family": f"synthetic-family-{(index // 2) % 8}" if label else None}
        obj = {"schema_version": 1, "apk_id": apk_id, "label": label, "metadata": metadata,
               "functions": functions, "calls": calls}
        graph_from_dict(obj)
        path = root / "graphs" / f"{apk_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        paths.append(path)
    build_index(root, paths)
    (root / "SYNTHETIC_ONLY.txt").write_text(
        "Generated graph fixtures for testing software only. These are not APKs or measured experiments.\n",
        encoding="utf-8")
    return root
