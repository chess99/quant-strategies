"""按本地清单校验原始来源工件的大小和 SHA-256。"""

import argparse
import json
import sys
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.store import sha256_file  # noqa: E402
from quant_research.paths import data_path  # noqa: E402


def resolve_artifact(value, data_root, qlib_root):
    windows = PureWindowsPath(value)
    if windows.drive:
        for marker, root in (("quant-research", data_root), ("cn_data", qlib_root)):
            parts = [part.lower() for part in windows.parts]
            if marker in parts:
                return root.joinpath(*windows.parts[parts.index(marker) + 1 :])
    return data_root / value


def verify(manifests, data_root, qlib_root):
    failures = []
    checked = 0
    for manifest in manifests:
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            artifacts = payload.get("source_files", payload.get("artifacts"))
            if not isinstance(artifacts, list) or not artifacts:
                raise ValueError("manifest has no source artifacts")
        except (OSError, ValueError) as exc:
            failures.append({"manifest": str(manifest), "reason": str(exc)})
            continue
        for artifact in artifacts:
            path = resolve_artifact(artifact["path"], data_root, qlib_root)
            try:
                if artifact.get("bytes") is not None and path.stat().st_size != artifact["bytes"]:
                    raise ValueError("size mismatch")
                if sha256_file(path) != artifact.get("sha256"):
                    raise ValueError("SHA-256 missing or mismatched")
            except (OSError, ValueError) as exc:
                failures.append({"manifest": str(manifest), "artifact": artifact["path"],
                                 "reason": str(exc)})
            else:
                checked += 1
    return {"verified": checked, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path, help="数据集清单或原始来源清单")
    parser.add_argument("--data-root", type=Path, default=data_path("quant-research"))
    parser.add_argument("--qlib-root", type=Path, default=data_path("qlib/cn_data"))
    args = parser.parse_args()
    report = verify(args.manifests, args.data_root, args.qlib_root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 2 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
