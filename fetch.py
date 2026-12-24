"""Download only public assets and reject unexpected bytes."""

import hashlib
import json
import subprocess
from pathlib import Path


def verify(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected checksum for {path}")


def prepare():
    for name, (url, digest) in json.loads(Path("sources.json").read_text()).items():
        output = Path("data") / name
        output.parent.mkdir(exist_ok=True, parents=True)
        if not output.exists():
            tmp = output.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "3",
                    "--max-time",
                    "300",
                    "--output",
                    str(tmp),
                    url,
                ],
                check=True,
            )
            verify(tmp, digest)
            tmp.replace(output)
        verify(output, digest)


if __name__ == "__main__":
    prepare()
