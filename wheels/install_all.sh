#!/usr/bin/env bash
# Install all fifteen v4.0.0 CPU wheels with the active Python, or set PYTHON.
set -euo pipefail
dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
python=${PYTHON:-python3}
base=https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0
mode=local
case "${1:-}" in
  --local) shift ;;
  --release|--github) mode=release; shift ;;
  -h|--help) echo "Usage: $0 [--local|--release] [--check | pip install options...]"; exit 0 ;;
esac
args=()
digests=()
while read -r hash file; do
  digests+=("$hash")
  if [[ $mode == local ]]; then
    args+=("$dir/$file")
  else
    args+=("$base/$file#sha256=$hash")
  fi
done <<'LOCK'
733c7f8167c0c966c98d179766a0a7fc26f96e7f2628af4b1c06e4a185cd29dc  bw_precond-3.10.0-py3-none-any.whl
886f60c971427eb17083f151183ab34662fc2a0b03821093219b66daeb829e0d  kv_geom_cache-0.4.0-py3-none-any.whl
48e883a96099d1940567060dd7c28ccd0e5e719729d4f6bba15681cfc37e40d8  cheby_muon-0.4.0-py3-none-any.whl
bcd425a462e936f9ba4b853dd4dd4eec0208162600a9cfd057a8a5bf1f66461f  lambert_rlvr-0.3.0-py3-none-any.whl
df3b9378ad684fed8bc99fc2d54091271c4e1bfadab3f361b5f1714d9f67e6eb  geom_stabilizer-0.3.0-py3-none-any.whl
eb5a91e5ed1d9f4218576d095c0777d0a5782893a4d98816885d3617547c69a1  skip_cayley_ssm-0.3.0-py3-none-any.whl
0f6319beff31fb8fde4069bdb1129d29960f1e792801f71152430fa392fe138b  tri_quant-0.2.1-py3-none-any.whl
960263e90741c3bcf6a56430bb7d9e149a3b53029eafab86b245efd2b65c6689  dyadic_muon-0.3.0-py3-none-any.whl
88b30145f6110315ed8dd7cf18f10d2caf2a54a3081a3a134e9a22c5590c2f9f  tt_shampoo-0.3.3-py3-none-any.whl
f89fadba1d034a74443b794e4f98849918ced4fe0f5536eb3162f54518c7bfe1  ultrametric_router-0.4.0-py3-none-any.whl
79b2fd3bdf1384317f6dc37556c241c6a83f31a14adbd6c75925b1a50bd91203  arb_tensor_engine-0.3.0-py3-none-any.whl
8b4e2bb76e9f98e24fa13637d83d925dfb0657d465c38cb8970b9a7a90206b97  geo_minimax_opt-0.2.14-py3-none-any.whl
3773891f938ba0f80a312f46599bb3ba225ff4672e623eab68e9d1f84dbf9a9f  varstep_geo_opt-0.2.17-py3-none-any.whl
7963a444f805cd59da21a0f590ec952dde78e722a79b4230184a1dd6e05e514a  lattice_opt-0.2.9-py3-none-any.whl
d99f71e57ac589f5434feacb7806561e46c77c24742f42bff0ffc399f197a574  reff_geo_opt-0.2.11-py3-none-any.whl
LOCK
"$python" - "$mode" "${digests[@]}" "${args[@]}" <<'PYTHON'
from hashlib import sha256
from pathlib import Path
import sys
if sys.version_info < (3, 11):
    sys.exit("Installing all fifteen engines requires Python 3.11+.")
if len(sys.argv) != 32:
    sys.exit("Incomplete v4.0.0 wheel list")
if sys.argv[1] == "local":
    for digest, filename in zip(sys.argv[2:17], sys.argv[17:]):
        path = Path(filename)
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            sys.exit(f"Missing wheel or SHA-256 mismatch: {path}")
    print("15/15 local wheel hashes match v4.0.0")
PYTHON
if [[ ${1:-} == --check ]]; then
  printf '%s\n' "${args[@]}"
  exit 0
fi
exec "$python" -m pip install "$@" "${args[@]}"
