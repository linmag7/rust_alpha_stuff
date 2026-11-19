#!/usr/bin/env python3
"""Check the native normal/build graph for known Alpha SDK blockers."""
import json
import hashlib
import sys
from pathlib import Path


def check(metadata, workdir):
    packages = {p['id']: p for p in metadata['packages']}
    resolve = metadata['resolve']
    nodes = {n['id']: n for n in resolve['nodes']}
    pending = [resolve['root']] if resolve.get('root') else list(metadata['workspace_members'])
    seen = set()
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        for dep in nodes[key].get('deps', []):
            if any(k.get('kind') != 'dev' for k in dep['dep_kinds']):
                pending.append(dep['pkg'])
    errors = []
    known = {'lfs-core': {'0.20.0'}, 'crossterm': {'0.28.1'}, 'which': {'4.4.2'}, 'process_control': {'5.2.0'}, 'rustix': {'1.1.3'}, 'sysinfo': {'0.27.8', '0.29.11', '0.33.1', '0.39.5', '0.39.6'}, 'terminal_size': {'0.2.6', '0.3.0', '0.4.1'}}
    for key in sorted(seen):
        p = packages[key]
        name, version = p['name'], p['version']
        features = set(nodes[key].get('features', []))
        if name == 'rustix' and version == '0.38.44':
            errors.append('rustix 0.38.44: libc backend still requires raw bindings; adapt which 4.4.2 to SDK rustix 1.1.5 instead')
        if name == 'linux-raw-sys':
            errors.append(f'{name} {version}: active raw Linux bindings lack validated Alpha support; trace with cargo tree -i {name}@{version} and use the libc backend')
        if name == 'crossterm' and version == '0.28.1' and 'libc' not in features:
            errors.append('crossterm 0.28.1: enable libc feature for configure and build')
        needs_patch = version in known.get(name, set())
        if name == 'rustix' and version == '1.1.5':
            needs_patch = bool(features & {'process', 'runtime', 'io_uring', 'thread'})
        if name == 'rustix' and version == '1.1.5' and 'thread' in features:
            # A private directory alone is insufficient: an older signal-only
            # patch still leaves 109 unresolved raw UAPI references in thread.
            crate_dir = Path(p['manifest_path']).parent
            manifest = Path(__file__).with_name('rustix-1.1.5-thread-files.json')
            expected_files = json.loads(manifest.read_text())
            for relative, digest in expected_files.items():
                source = crate_dir / relative
                if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                    errors.append('rustix 1.1.5 thread: apply the current Alpha libc threading patch; stale or missing ' + relative)
                    break
        if name == 'crossbeam-channel' and version in {'0.5.15', '0.5.16', '0.5.17'}:
            # The timer conversions need a compile-time branch, not the earlier
            # assert_eq-only guard which still emitted overreads at O0.
            needs_patch = 'std' in features
            if needs_patch:
                expected = json.loads(Path(__file__).with_name('crossbeam-channel-guard-files.json').read_text())
                source = Path(p['manifest_path']).parent / 'src/channel.rs'
                if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected[version]:
                    errors.append(f'crossbeam-channel {version}: apply the validated timer-result size guard; missing or stale src/channel.rs')
        if name == 'uucore' and version == '0.12.0':
            needs_patch = 'fs' in features
        if name == 'nix':
            affected = {'fs', 'signal', 'process', 'aio'} if version == '0.27.1' else {'fs'} if version in {'0.28.0', '0.29.0', '0.30.1'} else {'fs', 'resource', 'mman'}
            needs_patch = version in {'0.27.1', '0.28.0', '0.29.0', '0.30.1', '0.31.3'} and bool(features & affected)
        if needs_patch:
            expected = Path(workdir) / f'alpha-{name}-{version}' / 'Cargo.toml'
            if Path(p['manifest_path']).resolve() != expected.resolve():
                alias = {'0.27.1': 'nix_027', '0.28.0': 'nix_028', '0.29.0': 'nix_029 (also set package=nix)', '0.30.1': 'nix_030', '0.31.3': 'nix_031'}.get(version, name) if name == 'nix' else name
                if name == 'rustix' and version == '1.1.3':
                    alias = 'rustix_113 (also set package=rustix)'
                errors.append(f'{name} {version}: enable alpha-rust_patch_crate {name} {version} SOURCE {alias} in src_prepare')
    return errors


if __name__ == '__main__':
    problems = check(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])
    if problems:
        print('Known Alpha dependency blockers:', file=sys.stderr)
        for problem in problems:
            print('  ' + problem, file=sys.stderr)
        sys.exit(1)
    print('Known Alpha dependency preflight: PASS (not a full ABI validation)')
