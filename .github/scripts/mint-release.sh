#!/usr/bin/env bash
# Mints a release: builds the Swift binaries, stamps the version everywhere, commits, tags, pushes and publishes
# the release page with those binaries attached.
#
#     .github/scripts/mint-release.sh 6.0.0          # stable
#     .github/scripts/mint-release.sh 6.1.0-rc.1     # candidate, published as a prerelease
set -euo pipefail
version=$1 core=${1%%-*}
branch=$(git branch --show-current)
# The first release has no tag before it, so its notes start at the root commit.
previous=$(git describe --tags --abbrev=0 2>/dev/null || git rev-list --max-parents=0 HEAD)
git diff --quiet HEAD || { echo "mint-release: commit or stash your changes first"; exit 1; }

# The Swift binaries `Package.swift` names by checksum are built from this pushed head, stamped with the version
git push origin "$branch"
gh workflow run build-swift.yml --ref "$branch" -f version="$version"
sleep 5
run=$(gh run list --workflow build-swift.yml --branch "$branch" --event workflow_dispatch --limit 1 --json databaseId --jq '.[0].databaseId')
gh run watch "$run" --exit-status
assets=$(mktemp -d)
gh run download "$run" --name swift-xcframework --name swift-artifactbundle --dir "$assets"

IFS=. read -r major minor patch <<< "$core"
export version core major minor patch
echo "$version" > VERSION
perl -pi -e 's/^(version = ")[^"]+/$1$ENV{version}/' Cargo.toml pixi.toml mojo/pixi.toml
perl -pi -e 's/^(comptime BINDING_MAJOR = )[0-9]+$/$1$ENV{major}/' mojo/stringzilla/library.mojo
perl -pi -e 's/(subdirectory = "mojo", tag = "v)[^"]+/$1$ENV{version}/' mojo/README.md
perl -0pi -e 's/^(name = "stringzilla"\nversion = ")[^"]+/$1$ENV{version}/m' Cargo.lock
perl -pi -e 's/^(  "version": ")[^"]+/$1$ENV{version}/' package.json javascript/@stringzilla-*/package.json
perl -pi -e 's/("\@stringzilla\/[a-z0-9-]+": ")[^"]+/$1$ENV{version}/' package.json
perl -pi -e 's/^(    <Version>)[^<]+/$1$ENV{version}/' StringZilla.csproj
perl -pi -e 's/^(#define STRINGZILLA_VERSION_MAJOR )[0-9]+$/$1$ENV{major}/; s/^(#define STRINGZILLA_VERSION_MINOR )[0-9]+$/$1$ENV{minor}/; s/^(#define STRINGZILLA_VERSION_PATCH )[0-9]+$/$1$ENV{patch}/' c/stringzilla/types.h
perl -pi -e 's#(releases/download/v)[^"]+#$1$ENV{version}#' Package.swift
apple=$(sha256sum "$assets"/*/*.xcframework.zip | cut -c -64) portable=$(sha256sum "$assets"/*/*.artifactbundle.zip | cut -c -64)
perl -pi -e "s/^let appleChecksum = .*/let appleChecksum = \"$apple\"/; s/^let portableChecksum = .*/let portableChecksum = \"$portable\"/" Package.swift
git commit -am "Release: v$version"
.github/scripts/check-release.sh "v$version" # catches a missed site even where `core.hooksPath` is unset
git tag -a "v$version" -m "Release: v$version"
git push --atomic origin "$branch" "v$version"

# Candidates never take "Latest", and neither does a patch to an older line.
flags=()
[[ $version == *-rc.* ]] && flags+=(--prerelease --title "Candidate v$version")
[ "$(git tag -l 'v*' --sort=-v:refname | grep -v -- - | head -1)" = "v$version" ] || flags+=(--latest=false)
gh release create "v$version" --verify-tag --notes "$(git log --no-merges --format='- %s (%h)' "$previous..v$version^")" \
    "${flags[@]}" "$assets"/*/*.zip
