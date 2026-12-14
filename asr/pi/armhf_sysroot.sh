#!/bin/sh
# Extract signed Debian packages into an isolated build directory; run on a Linux build PC.
set -eu
base=$(realpath -m "${1:?build directory required}")
key=$(realpath "${2:?trusted Debian archive keyring required}")
test -r "$key"
mkdir -p "$base"
if [ -n "$(ls -A "$base")" ] && [ ! -f "$base/.mingtu-armhf-build" ]; then
    echo "Choose an empty private build directory" >&2; exit 1
fi
touch "$base/.mingtu-armhf-build"
mkdir -p "$base/apt/etc/parts" "$base/apt/lists/partial" "$base/apt/cache/archives/partial" "$base/root/usr" "$base/tmp"
touch "$base/apt/status"
if [ ! -e "$base/root/lib" ]; then ln -s usr/lib "$base/root/lib"; fi
printf 'deb [arch=armhf signed-by=%s] https://deb.debian.org/debian trixie main\n' "$key" > "$base/apt/etc/sources.list"
cat > "$base/apt/config" <<EOF
APT::Architecture "armhf";
APT::Architectures {"armhf";};
Dir::Etc::Parts "$base/apt/etc/parts";
Dir::Etc::main "/dev/null";
Dir::Etc::sourcelist "$base/apt/etc/sources.list";
Dir::Etc::sourceparts "$base/apt/etc/parts";
Dir::Etc::PreferencesParts "$base/apt/etc/parts";
Dir::State::lists "$base/apt/lists";
Dir::State::status "$base/apt/status";
Dir::Cache "$base/apt/cache";
Dir::Cache::archives "$base/apt/cache/archives";
Dir::Log "$base/apt";
Acquire::Languages "none";
Acquire::Retries "2";
APT::Install-Recommends "false";
Debug::NoLocking "true";
EOF
export APT_CONFIG="$base/apt/config"
apt-get update
apt-get -y --download-only --no-install-recommends install python3-onnxruntime python3.13 python3-numpy
for f in "$base"/apt/cache/archives/*.deb; do dpkg-deb -x "$f" "$base/root"; done
libs="$base/root/usr/lib/arm-linux-gnueabihf"
for name in blas lapack; do ln -sfn "$name/lib$name.so.3" "$libs/lib$name.so.3"; done
sha256sum "$base"/apt/cache/archives/*.deb > "$base/package-sha256.txt"
