#!/bin/zsh
# Builds server and app (Release). Needs Xcode + Metal Toolchain. Exits non-zero if the build fails.
set -e
cd "$(dirname "$0")"
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
LOG=.xcbuild/last-build.log
mkdir -p .xcbuild
# resolve packages first so patches/apply.py can fix known bugs in the checkouts (idempotent)
[ -d .xcbuild/SourcePackages/checkouts/mlx-swift ] || xcodebuild -resolvePackageDependencies -scheme ComfyUI-S-Package \
  -derivedDataPath .xcbuild -skipPackagePluginValidation > /dev/null 2>&1
python3 patches/apply.py
# The package scheme also contains tests. Keep coverage counters out of the shipped binaries.
xcodebuild -scheme ComfyUI-S-Package -configuration Release ENABLE_CODE_COVERAGE=NO CLANG_COVERAGE_MAPPING=NO -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath .xcbuild -skipPackagePluginValidation -skipMacroValidation build "$@" > $LOG 2>&1 || true
grep -E "error:|BUILD (SUCCEEDED|FAILED)" $LOG | grep -v "/.xcbuild/SourcePackages/" | head -40 || true
grep -q "BUILD SUCCEEDED" $LOG
