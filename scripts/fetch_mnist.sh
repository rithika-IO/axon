#!/usr/bin/env bash
#
# Downloads the MNIST dataset into data/mnist/, verifying every file (D27 in docs/design/data.md).
# Files that are already there are skipped. Usage, from any directory:
#     scripts/fetch_mnist.sh
#
# Works with bash 3.2 (macOS) and newer. Needs curl, gzip, and sha256sum or shasum.

set -euo pipefail

mirrors=(
    "https://ossci-datasets.s3.amazonaws.com/mnist"
    "https://storage.googleapis.com/cvdf-datasets/mnist"
)

# Name of the unpacked file, then the SHA-256 of its .gz download.
files=(
    "train-images-idx3-ubyte 440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609"
    "train-labels-idx1-ubyte 3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"
    "t10k-images-idx3-ubyte 8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"
    "t10k-labels-idx1-ubyte f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"
)

fail() {
    echo "error: $*" >&2
    exit 1
}

# Prints the SHA-256 of a file. Linux has sha256sum; older macOS versions only have shasum.
sha256_of() {
    if command -v sha256sum > /dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}

# Downloads $1.gz to $3, trying each mirror until one delivers a file with SHA-256 $2.
download_verified() {
    local name="$1" expected="$2" target="$3"
    local mirror actual
    for mirror in "${mirrors[@]}"; do
        echo "downloading $mirror/$name.gz"
        if ! curl --fail --silent --show-error --location --connect-timeout 15 --max-time 600 \
            --output "$target" "$mirror/$name.gz"; then
            echo "warning: download failed" >&2
            continue
        fi
        actual="$(sha256_of "$target")"
        if [[ "$actual" == "$expected" ]]; then
            return 0
        fi
        echo "warning: wrong checksum: expected $expected, got $actual" >&2
    done
    return 1
}

for tool in curl gzip; do
    command -v "$tool" > /dev/null 2>&1 || fail "$tool is required but was not found"
done
command -v sha256sum > /dev/null 2>&1 || command -v shasum > /dev/null 2>&1 ||
    fail "sha256sum or shasum is required but neither was found"

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target_dir="$repo_dir/data/mnist"
mkdir -p "$target_dir"

# The temporary folder is on the same disk as the target, so that mv is a single rename: a file
# appears in data/mnist/ complete and verified, or not at all.
tmp_dir="$(mktemp -d "$repo_dir/data/.fetch_mnist.XXXXXX")"
trap 'rm -rf "$tmp_dir"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for entry in "${files[@]}"; do
    name="${entry%% *}"
    checksum="${entry##* }"
    if [[ -f "$target_dir/$name" ]]; then
        echo "already there: $name"
        continue
    fi
    download_verified "$name" "$checksum" "$tmp_dir/$name.gz" ||
        fail "could not download a valid $name.gz from any mirror"
    gzip -dc "$tmp_dir/$name.gz" > "$tmp_dir/$name"
    mv "$tmp_dir/$name" "$target_dir/$name"
done

echo "MNIST is ready in $target_dir"
