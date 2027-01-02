# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# BladeRT is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cache SDK communication adapters independently of model, layer and shape."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from sgl_npu_mega.paths import (
    compiler_arch_prefix as _arch_prefix,
    compiler_environment as _compiler_env,
)


def _device_toolchain(cann, source=None):
    arch = _arch_prefix()
    sdk = cann / 'compiler/tikcpp/tikcfw'
    compiler = cann / 'tools/bisheng_compiler/bin'
    includes = [sdk, sdk / 'impl', sdk / 'interface', sdk / 'lib', sdk / 'tiling',
                cann / 'include', cann / f'{arch}/include']
    if source is not None:
        common = source.parents[1] / 'ascendc/src/common'
        if common.is_dir():
            includes.insert(0, common)
        includes.insert(0, source)
    device_flags = [str(compiler / 'ccec'), '-O2', '-xcce', '-std=c++17',
                    '--cce-aicore-only', '--cce-aicore-arch=dav-c310-vec', '--cce-auto-sync=off',
                    '-D__AIV__', *[f'-I{p}' for p in includes]]
    return arch, sdk, compiler, device_flags


class SdkBuildError(RuntimeError):
    """An SDK compiler or linker command failed during collective preflight."""

    def __init__(self, error, diagnostic, stderr):
        self.cmd = error.cmd
        self.returncode = error.returncode
        self.diagnostic = diagnostic
        self.stderr = stderr
        super().__init__(f'{error}\nSDK build log: {diagnostic}\n{stderr}')


def _run_sdk_command(command, *, log, cache, work, env):
    try:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    except subprocess.CalledProcessError as error:
        log.flush()
        diagnostic = cache / 'last.failed.log'
        build_log = work / 'build.log'
        shutil.copyfile(build_log, diagnostic)
        stderr = error.stderr or build_log.read_text(errors='replace')
        raise SdkBuildError(error, diagnostic, stderr[-8192:]) from error


def _build_plan(source, cann, work, templates):
    arch, sdk, compiler, device_flags = _device_toolchain(cann, source)
    units, links, sdk_objects = [], [], set()

    def add_device(name, text, kernel=None):
        unit, obj = work / f'{name}.cpp', work / f'{name}.o'
        unit.write_text(text)
        units.append((device_flags, unit, obj))
        objects = [str(obj)]
        if kernel is not None:
            sdk_objects.add(kernel)
            objects.append(str(kernel))
        links.append([str(compiler / 'ld.lld'), '-m', 'aicorelinux', '-Ttext=0', '-static',
                      '--no-undefined', *objects, '-o', str(work / f'{name}.bin')])

    for dtype, sdk_dtype in (('bfloat16', 'BFP16'), ('float32', 'FP32')):
        entry = f'mk_sdk_allgather_{dtype}'
        text = templates[source / 'client.cpp.in'].decode()
        add_device(dtype, text.replace('SDK_DTYPE', f'AscendC::HCCL_DATA_TYPE_{sdk_dtype}')
                   .replace('SDK_GLOBAL', entry).replace('SDK_CHILD', f'{entry}_impl'))
        for scheme in ('oneshot', 'twoshot'):
            suffix = f'{scheme}_{dtype}'
            kernel = cann / 'lib64' / f'hccl_ar_superkernel_mesh_1d_{suffix}_v2.o'
            if kernel.is_file():
                entry = f'mk_sdk_allreduce_{suffix}'
                text = templates[source / 'allreduce.cpp.in'].decode()
                add_device(f'allreduce_{suffix}', text
                           .replace('SDK_IMPLEMENTATION', f'sk_allreduce_mesh_1d_{suffix}')
                           .replace('SDK_GLOBAL', entry).replace('SDK_CHILD', f'{entry}_impl'), kernel)
    add_device('p2p_allreduce_bfloat16', templates[source / 'p2p_allreduce.cpp.in'].decode())
    platform_dir = cann / arch
    host_includes = [cann / 'pkg_inc', cann / 'include', platform_dir / 'pkg_inc', platform_dir / 'include',
                     platform_dir / 'include/hcomm', platform_dir / 'asc/include', sdk / 'tiling', sdk, sdk / 'lib']
    host_flags = [shutil.which('g++'), '-fPIC', '-std=c++17', '-O2', '-D_GLIBCXX_USE_CXX11_ABI=0',
                  *[f'-I{p}' for p in host_includes]]
    if host_flags[0] is None:
        raise RuntimeError('SDK communication adapters require g++')
    objects = []
    for name in ('tiling', 'mc2_resource', 'replay_service', 'p2p_ipc'):
        obj = work / f'{name}.o'
        units.append((host_flags, source / f'{name}.cpp', obj))
        objects.append(str(obj))
    links.append([host_flags[0], '-shared', *objects, '-Wl,--no-as-needed',
                  str(cann / 'lib64/libtiling_api.a'), f'-L{cann / "lib64"}',
                  '-lhccl', '-lhcomm', '-lascendcl', '-lruntime', '-lplatform', '-lregister',
                  '-lgraph_base', '-lascendalog', '-lc_sec', '-ldl', f'-Wl,-rpath,{cann / "lib64"}',
                  '-o', str(work / 'host.so')])
    return units, links, sdk_objects


def _dependencies(path, work):
    # GCC and Clang depfiles use Make escaping, including $$ for a literal $.
    target, separator, body = path.read_text().replace('\\\n', '').partition(':')
    if not separator or target.strip() != 'mk_sdk':
        raise RuntimeError(f'Invalid SDK compiler dependency file: {path}')
    words = re.findall(r'(?:\\[\s#]|[^\s])+', body)
    def unescape(match):
        slashes, character = match.groups()
        count = len(slashes) // 2 if character.isspace() else len(slashes) - 1
        return '\\' * count + character

    paths = {Path(re.sub(r'(\\+)([\s#])', unescape, word).replace('$$', '$')).absolute()
             for word in words}
    return {path for path in paths if work not in path.parents}


def _fingerprint(paths, snapshots=None):
    snapshots = snapshots or {}
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path).encode())
        digest.update(b'\0')
        digest.update(snapshots[path] if path in snapshots else path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def _valid_artifacts(root, names):
    try:
        artifacts = json.loads((root / 'artifacts.json').read_text())
        return (isinstance(artifacts, dict) and set(artifacts) == set(names)
                and all(hashlib.sha256((root / name).read_bytes()).hexdigest() == artifacts[name]
                        for name in names))
    except (OSError, ValueError):
        return False


def _hash_tool_stats(digest, units, links, extra_tools=()):
    tools = {Path(flags[0]) for flags, _, _ in units} | {Path(command[0]) for command in links}
    for path in sorted(tools | set(extra_tools)):
        if path.is_file():
            stat = path.stat()
            digest.update(f'{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
        else:
            digest.update(f'{path}:missing'.encode())


def _hash_commands(digest, units, links, work=None):
    work_prefix = str(work) if work is not None else None

    def normalize(arg):
        text = str(arg)
        return Path(text).name if work_prefix and text.startswith(work_prefix) else text

    for flags, unit, obj in units:
        digest.update(('U:' + '\0'.join(normalize(a) for a in (*flags, unit, obj)) + '\n').encode())
    for command in links:
        digest.update(('L:' + '\0'.join(normalize(a) for a in command) + '\n').encode())


def _fast_cache_key(
    cann, source, templates, sdk_objects, units, links, *, work=None, extra_tools=(),
    include_host: bool = True, extra_headers=(),
):
    digest = hashlib.sha256(f'{cann}:{_arch_prefix()}'.encode())
    watched = (
        set(templates)
        | {Path(__file__)}
        | set(sdk_objects)
        | {p for p in extra_headers if p.is_file()}
        | {p for p in (cann / 'compiler/version.info', cann / 'opp/version.info') if p.is_file()}
    )
    if include_host:
        watched |= {source / f'{name}.cpp' for name in ('tiling', 'mc2_resource', 'replay_service', 'p2p_ipc')}
        watched |= {p for p in (source / 'p2p_channel_layout.h', source / 'p2p_mhc_post_common.h') if p.is_file()}
    for path in sorted(watched):
        digest.update(str(path).encode())
        digest.update(b'\0')
        digest.update(templates[path] if path in templates else path.read_bytes())
        digest.update(b'\0')
    _hash_commands(digest, units, links, work=work)
    _hash_tool_stats(digest, units, links, extra_tools)
    return digest.hexdigest()[:24]


def _deps_meta_valid(deps_meta) -> bool:
    """Verify that all transitive headers recorded in the last full dependency scan still exist with unchanged size and mtime."""
    if not isinstance(deps_meta, list) or not deps_meta:
        return False
    try:
        for item in deps_meta:
            if not isinstance(item, list) or len(item) != 3:
                return False
            path_str, size, mtime_ns = item
            if not isinstance(path_str, str) or not path_str or type(size) is not int or type(mtime_ns) is not int:
                return False
            st = Path(path_str).stat()
            if st.st_size != size or st.st_mtime_ns != mtime_ns:
                return False
    except (OSError, TypeError, ValueError):
        return False
    return True


def _lookup_fast_cache(cache, fast_key, names):
    try:
        index = json.loads((cache / 'fast_index.json').read_text())
        entry = index.get(fast_key) if isinstance(index, dict) else None
        if isinstance(entry, dict):
            root_name = entry.get('root')
            deps_meta = entry.get('deps_meta')
            if isinstance(root_name, str) and _deps_meta_valid(deps_meta):
                root = cache / root_name
                if _valid_artifacts(root, names):
                    return root
    except (OSError, ValueError, TypeError):
        pass
    return None


def _record_fast_cache(cache, fast_key, root_name, root):
    index_path = cache / 'fast_index.json'
    try:
        dep_paths = json.loads((root / 'dependencies.json').read_text())
        if not isinstance(dep_paths, list):
            return
        deps_meta = []
        for dep in dep_paths:
            if not isinstance(dep, str) or not dep:
                return
            st = Path(dep).stat()
            deps_meta.append([dep, st.st_size, st.st_mtime_ns])
    except (OSError, ValueError, TypeError):
        return
    lock_path = cache / '.fast_index.lock'
    try:
        with lock_path.open('a+') as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                index = json.loads(index_path.read_text())
                if not isinstance(index, dict):
                    index = {}
            except (OSError, ValueError):
                index = {}
            index[fast_key] = {'root': root_name, 'deps_meta': deps_meta}
            tmp = cache / f'.fast_index.{os.getpid()}.tmp'
            try:
                tmp.write_text(json.dumps(index, indent=2))
                tmp.replace(index_path)
            except OSError:
                tmp.unlink(missing_ok=True)
    except OSError:
        pass


def _artifact_cache_key(cann, fingerprint, units, links, extra_tools, *, work=None):
    digest = hashlib.sha256(f'{cann}:{_arch_prefix()}:{fingerprint}'.encode())
    _hash_commands(digest, units, links, work=work)
    _hash_tool_stats(digest, units, links, extra_tools)
    return digest.hexdigest()[:24]


def _publish_artifacts(work, root, names, commands, dependencies, log):
    """Publish the hash manifest last so partial builds cannot pass validation."""
    artifacts = {name: hashlib.sha256((work / name).read_bytes()).hexdigest() for name in names}
    for name in names:
        (work / name).replace(root / name)
    (root / 'commands.json').write_text(json.dumps(commands, indent=2))
    (root / 'dependencies.json').write_text(json.dumps(sorted(map(str, dependencies)), indent=2))
    log.flush()
    shutil.copyfile(work / 'build.log', root / 'build.log')
    metadata = work / 'artifacts.json'
    metadata.write_text(json.dumps(artifacts, indent=2))
    metadata.replace(root / metadata.name)


def _locked_artifact_build(cache, cann, work, templates, units, links, *, label,
                           extra_inputs=frozenset(), extra_tools=frozenset()):
    """Scan dependencies before locking and revalidate them before publication."""
    names = tuple(Path(command[-1]).name for command in links)
    environment = _compiler_env()
    commands, dependencies = [], set()
    with (work / 'build.log').open('w') as log:
        def run(command):
            commands.append(command)
            _run_sdk_command(command, log=log, cache=cache, work=work, env=environment)

        # -M includes implicit system headers as well as SDK transitive headers.
        # Use the same architecture, macros and include ordering as compilation;
        # scanning again also detects newly added headers shadowing older ones.
        for flags, unit, obj in units:
            depfile = obj.with_suffix('.scan.d')
            run([*flags, '-M', '-MT', 'mk_sdk', '-MF', str(depfile), str(unit)])
            dependencies.update(_dependencies(depfile, work))
        inputs = dependencies | extra_inputs | templates.keys() | {Path(__file__)}
        inputs.update(path for path in (cann / 'compiler/version.info', cann / 'opp/version.info')
                      if path.is_file())
        fingerprint = _fingerprint(inputs, templates)
        root = cache / _artifact_cache_key(cann, fingerprint, units, links, extra_tools, work=work)
        if _valid_artifacts(root, names):
            return root
        root.mkdir(exist_ok=True)
        with (root / 'build.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if _fingerprint(inputs) != fingerprint:
                raise RuntimeError(f'{label} compilation dependencies changed while waiting; retry the build')
            if _valid_artifacts(root, names):
                return root
            compiled_dependencies = set()
            for flags, unit, obj in units:
                depfile = obj.with_suffix('.compile.d')
                run([*flags, '-MD', '-MT', 'mk_sdk', '-MF', str(depfile),
                     '-c', str(unit), '-o', str(obj)])
                compiled_dependencies.update(_dependencies(depfile, work))
            for command in links:
                run(command)
            if compiled_dependencies != dependencies or _fingerprint(inputs) != fingerprint:
                raise RuntimeError(f'{label} compilation dependencies changed during the build; retry the build')
            _publish_artifacts(work, root, names, commands, dependencies, log)
            return root


def build_sdk_hccl(home, cann):
    cann = Path(cann).resolve()
    source = Path(__file__).with_name('sources')
    cache = Path(home).resolve() / 'native_hccl'
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='dependencies-', dir=cache) as temporary:
        work = Path(temporary)
        templates = {path: path.read_bytes() for path in
                     (source / 'client.cpp.in', source / 'allreduce.cpp.in',
                      source / 'p2p_allreduce.cpp.in')}
        units, links, sdk_objects = _build_plan(source, cann, work, templates)
        names = tuple(Path(command[-1]).name for command in links)
        fast_key = _fast_cache_key(
            cann, source, templates, sdk_objects, units, links,
            work=work, extra_tools=(cann / 'lib64/libtiling_api.a',),
        )
        cached_root = _lookup_fast_cache(cache, fast_key, names)
        if cached_root is not None:
            return cached_root
        root = _locked_artifact_build(
            cache, cann, work, templates, units, links, label='SDK',
            extra_inputs=sdk_objects, extra_tools={cann / 'lib64/libtiling_api.a'},
        )
        _record_fast_cache(cache, fast_key, root.name, root)
        return root


def _build_single_p2p_binary(home, cann, *, template_name, cache_subdir, bin_name, label, extra_flags=()):
    """Build and cache a standalone P2P device binary under ``cache_subdir``."""
    cann = Path(cann).resolve()
    source = Path(__file__).with_name('sources')
    template_path = source / template_name
    if not template_path.is_file():
        return None
    cache = Path(home).resolve() / cache_subdir
    cache.mkdir(parents=True, exist_ok=True)
    _, _, compiler, device_flags = _device_toolchain(cann, source)
    compile_flags = [*device_flags, *extra_flags]
    stem = Path(bin_name).stem
    extra_headers = [source / 'p2p_channel_layout.h', source / 'p2p_mhc_post_common.h']
    if template_name == 'p2p_allreduce_add_rms.cpp.in' or any('MK_FUSE_MHC_SINKHORN' in f for f in extra_flags):
        common_dir = source.parents[1] / 'ascendc/src/common'
        extra_headers.extend((source / 'p2p_mhc_sinkhorn_tail.h', common_dir / 'mx_quant.h', common_dir / 'mhc_reduce.h'))
    with tempfile.TemporaryDirectory(prefix=f'{label.lower()}-', dir=cache) as temporary:
        work = Path(temporary)
        raw = template_path.read_bytes()
        unit, obj = work / f'{stem}.cpp', work / f'{stem}.o'
        unit.write_text(raw.decode())
        link = [str(compiler / 'ld.lld'), '-m', 'aicorelinux', '-Ttext=0', '-static',
                '--no-undefined', str(obj), '-o', str(work / bin_name)]
        templates = {template_path: raw}
        units, links = [(compile_flags, unit, obj)], [link]
        fast_key = _fast_cache_key(
            cann, source, templates, (), units, links,
            work=work, include_host=False, extra_headers=extra_headers,
        )
        cached_root = _lookup_fast_cache(cache, fast_key, (bin_name,))
        if cached_root is not None:
            return cached_root / bin_name
        root = _locked_artifact_build(
            cache, cann, work, templates, units, links,
            label=label,
        )
        _record_fast_cache(cache, fast_key, root.name, root)
        return root / bin_name


_P2P_BINARY_SPECS = {
    'top1': ('p2p_top1_allgather_select.cpp.in', 'native_draft_top1', 'p2p_top1_allgather_select.bin', 'DraftTop1', ()),
    'twoshot': ('p2p_allreduce_twoshot.cpp.in', 'native_hccl_twoshot', 'p2p_allreduce_push_twoshot_bfloat16.bin', 'TwoShot', ()),
    'mhc_post': ('p2p_allreduce.cpp.in', 'native_hccl_mhc_post', 'p2p_allreduce_mhc_post_bfloat16.bin', 'OneShotMhcPost', ('-DMK_FUSE_MHC_POST',)),
    'mhc_row': ('p2p_allreduce.cpp.in', 'native_hccl_mhc_row', 'p2p_allreduce_mhc_row_bfloat16.bin', 'OneShotMhcPost', ('-DMK_FUSE_MHC_POST', '-DMK_MHC_ROW_ALIGN')),
    'twoshot_mhc_post': ('p2p_allreduce_twoshot.cpp.in', 'native_hccl_twoshot_mhc_post', 'p2p_allreduce_push_twoshot_mhc_post_bfloat16.bin', 'TwoShotMhcPost', ('-DMK_FUSE_MHC_POST',)),
    'mhc_row_moe': ('p2p_allreduce.cpp.in', 'native_hccl_mhc_row_moe', 'p2p_allreduce_mhc_row_moe_bfloat16.bin', 'OneShotMhcPostMoe', ('-DMK_FUSE_MHC_POST', '-DMK_MHC_ROW_ALIGN', '-DMK_FUSE_MOE_FINALIZE')),
    'twoshot_mhc_post_moe': ('p2p_allreduce_twoshot.cpp.in', 'native_hccl_twoshot_mhc_post_moe', 'p2p_allreduce_push_twoshot_mhc_post_moe_bfloat16.bin', 'TwoShotMhcPostMoe', ('-DMK_FUSE_MHC_POST', '-DMK_FUSE_MOE_FINALIZE')),
    **{
        f"mhc_row_pre4{'_moe' if fm else ''}_{tm}": (
            'p2p_allreduce.cpp.in',
            f"native_hccl_mhc_row_pre4{'_moe' if fm else ''}_{tm}",
            f"p2p_allreduce_mhc_row_pre4{'_moe' if fm else ''}_{tm}_bfloat16.bin",
            f"OneShotMhcRowPre4{'Moe' if fm else ''}{tm.capitalize()}",
            ('-DMK_FUSE_MHC_POST', '-DMK_MHC_ROW_ALIGN', '-DMK_FUSE_MHC_PRE4',
             *(['-DMK_FUSE_MOE_FINALIZE'] if fm else []), f'-DMK_FUSE_MHC_SINKHORN={sid}'),
        )
        for fm, tm, sid in ((False, 'rms', 1), (True, 'rms', 1), (False, 'smx', 2), (True, 'smx', 2), (False, 'dmx', 3))
    },
    'vocab_ag_fp32': ('p2p_vocab_allgather_fp32.cpp.in', 'native_hccl_vocab_ag_fp32', 'p2p_vocab_allgather_fp32.bin', 'P2PVocabAllGatherFp32', ()),
    'add_rms_dmx': ('p2p_allreduce_add_rms.cpp.in', 'native_hccl_add_rms_dmx', 'p2p_allreduce_add_rms_dmx_bfloat16.bin', 'OneShotAddRmsDmx', ()),
    'moe_add_rms_smx': ('p2p_allreduce_add_rms.cpp.in', 'native_hccl_moe_add_rms_smx', 'p2p_allreduce_moe_add_rms_smx_bfloat16.bin', 'OneShotMoeAddRmsSmx', ('-DMK_FUSE_DRAFT_MOE',)),
}


def _build_p2p_spec(home, cann, spec_key):
    template_name, cache_subdir, bin_name, label, extra_flags = _P2P_BINARY_SPECS[spec_key]
    return _build_single_p2p_binary(
        home, cann, template_name=template_name, cache_subdir=cache_subdir,
        bin_name=bin_name, label=label, extra_flags=extra_flags,
    )


def build_p2p_top1(home, cann):
    """Build and cache the standalone 8-rank top-1 selection binary during graph warmup."""
    return _build_p2p_spec(home, cann, 'top1')


def build_p2p_vocab_allgather_fp32(home, cann):
    """编译并缓存 64-AIV 纯 P2P 词表 AllGather + 转置 + FP32 融合核二进制。"""
    return _build_p2p_spec(home, cann, 'vocab_ag_fp32')


def build_p2p_twoshot(home, cann):
    """Build and cache the opt-in P2P Direct-Push TwoShot binary in ``native_hccl_twoshot``."""
    return _build_p2p_spec(home, cann, 'twoshot')


def build_p2p_mhc_post(home, cann, *, row_align=False, fuse_pre4=False, fuse_moe=False, sinkhorn_tail=None):
    """编译并缓存 OneShot P2P AllReduce + MhcPost（可选融合 MoE Finalize 及 Pre4+Sinkhorn 尾融合）设备二进制。"""
    if fuse_pre4 or sinkhorn_tail is not None:
        if not (row_align and fuse_pre4 and sinkhorn_tail in ('rms', 'smx', 'dmx')) or (fuse_moe and sinkhorn_tail == 'dmx'):
            raise ValueError(
                f'Unsupported sinkhorn_tail={sinkhorn_tail!r} for row_align={row_align}, fuse_pre4={fuse_pre4}, fuse_moe={fuse_moe}'
            )
        spec = f"mhc_row_pre4{'_moe' if fuse_moe else ''}_{sinkhorn_tail}"
    else:
        if fuse_moe and not row_align:
            raise ValueError('OneShot non-row-aligned mhc_post does not support fuse_moe')
        base = 'mhc_row' if row_align else 'mhc_post'
        spec = f'{base}_moe' if fuse_moe else base
    return _build_p2p_spec(home, cann, spec)


def build_p2p_twoshot_mhc_post(home, cann, *, fuse_moe=False):
    """编译并缓存 Direct-Push TwoShot P2P AllReduce + MhcPost（可选融合 MoE Finalize）设备二进制。"""
    return _build_p2p_spec(home, cann, 'twoshot_mhc_post_moe' if fuse_moe else 'twoshot_mhc_post')


def build_p2p_add_rms(home, cann, *, fuse_moe=False, tail_mode='dmx'):
    """编译并缓存面向 1..8 行 Draft 的 OneShot P2P AllReduce + Add + RMSNorm (+ MXFP8 / MoE Finalize) 二进制。"""
    key = {
        (False, 'dmx'): 'add_rms_dmx',
        (True, 'smx'): 'moe_add_rms_smx',
    }.get((bool(fuse_moe), tail_mode))
    if key is None:
        raise ValueError(f'Unsupported p2p_add_rms combination: fuse_moe={fuse_moe!r}, tail_mode={tail_mode!r}')
    return _build_p2p_spec(home, cann, key)
