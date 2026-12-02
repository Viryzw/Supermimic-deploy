#!/usr/bin/env bash
# Build on the Linux machine that will run the DDS bridge.
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
  echo 'The native Unitree SDK2 bridge requires Linux x86_64 or aarch64.' >&2
  exit 1
fi
deploy_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_dir="$deploy_dir/build"
sdk_commit=8e1b927586712edd6a4c29d50dd52dff1e163439
sdk_root="${UNITREE_SDK2_ROOT:-$build_dir/vendor/unitree_sdk2}"

if [[ -z "${UNITREE_SDK2_ROOT:-}" && ! -f "$sdk_root/include/unitree/idl/hg/LowCmd_.hpp" ]]; then
  mkdir -p "$sdk_root"
  git -C "$sdk_root" init -q
  git -C "$sdk_root" fetch --depth 1 https://github.com/unitreerobotics/unitree_sdk2.git "$sdk_commit"
  git -C "$sdk_root" checkout --detach "$sdk_commit"
fi
if [[ ! -f "$sdk_root/include/unitree/idl/hg/LowCmd_.hpp" ]]; then
  echo "Set UNITREE_SDK2_ROOT to a G1-capable SDK2 checkout. No LowCmd_.hpp under $sdk_root/include." >&2
  exit 1
fi
sdk_root="$(cd -- "$sdk_root" && pwd)"
cmake -S "$deploy_dir/cpp" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DUNITREE_SDK2_ROOT="$sdk_root"
cmake --build "$build_dir" --parallel 2
echo "Built $build_dir/g1_bridge"
