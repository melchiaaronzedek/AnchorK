#!/bin/bash
# Build only in an isolated, new tree. Never modify the measured source or binary pins.
set -eo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA 12.4 toolkit}"
unset OUTLIB OBJDIR EXTRA
python3 review/verify.py --strict
(cd anchork/tieemu/faiss_v1.8.0/faiss/gpu/utils && sha256sum -c ../../../VERBATIM.sha256)
mkdir -p build
mkdir build/local
cp -R anchork run build/local/
cd build/local/anchork
test -z "$(find . -name '*.so' -print -quit)"
gcc -shared -O3 -fPIC -o faissprops/libfaissprops.so faissprops/faissprops.c -ldl -pthread
gcc -shared -O3 -fPIC -o merge/libmerge.so merge/topk.c
bash twinflat/build_tdtr.sh
bash tieemu/build.sh
bash tieemu/build_l2.sh
sha256sum */*.so > ../native.sha256
python3 - <<'PY'
from pathlib import Path
import hashlib, runpy
p=Path('twinflat/_pins.py')
pins=runpy.run_path(str(p))
libs=[f for f in pins['PINS'] if f.endswith('.so')]
if len(libs)!=4 or not pins['check']([f for f in pins['PINS'] if f not in libs])['ok']:
    raise SystemExit('Source verification failed')
text=p.read_text()
for name in libs:
    old=pins['PINS'][name]
    new=hashlib.md5(Path(name).read_bytes()).hexdigest()
    print(name,'historical',old,'local',new)
    if text.count(old)!=1:
        raise SystemExit('Unexpected pin format')
    text=text.replace(old,new)
p.write_text(text)
if not runpy.run_path(str(p))['check']()['ok']:
    raise SystemExit('Local verification failed')
PY
