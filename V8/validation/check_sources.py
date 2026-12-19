from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[1]/'source'
for line in (root/'SHA256SUMS.txt').read_text().splitlines():
    digest,name=line.split('  ',1)
    assert hashlib.sha256((root/'python'/name).read_bytes()).hexdigest()==digest,name
print('SOURCE SHA256 PASS')
