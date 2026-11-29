"""Download the checksummed public RJDB files into ignored raw storage."""

import hashlib
from urllib.request import urlopen

from .rjdb import CHECKSUMS, RAW, REVISION


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    base = f"https://raw.githubusercontent.com/megagonlabs/rjdb/{REVISION}/"
    sources = {name: f"data/{name}" for name in CHECKSUMS}
    sources.update({"LICENSE": "LICENSE", "README.md": "data/README.md",
                    "UPSTREAM_README.md": "README.md"})
    for local_name, upstream_name in sources.items():
        destination = RAW / local_name
        expected = CHECKSUMS.get(local_name)
        if destination.exists():
            if expected and hashlib.sha256(destination.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Existing {local_name} failed verification. Preserve and inspect it.")
            continue
        with urlopen(base + upstream_name, timeout=60) as response:
            contents = response.read()
        if expected and hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError(f"Downloaded {local_name} failed SHA-256 verification.")
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(contents)
        temporary.replace(destination)
    print(f"RJDB {REVISION} public files verified in {RAW}.")


if __name__ == "__main__":
    main()
