# EP64 整网候选：构建 wheel 与运行说明

本分支 `meng-jia/DeepEP:perf/ep64-network-kernel` 直接基于 `train-w8a8` 的 `7d0dbf56dc0a7c6ae4aff9f9c83523035daf56a1`，不包含 PR24 Dispatch 双轮转。以下按分支获取后冻结实际 SHA。原生编译、设备精度、性能、整网训练质量均为 **NOT_RUN**；主机检查不证明设备可用或收益。

动机来自用户提供的非柜9整网运行中的 rank56 MegaMoE trace，见[来源与离线分析](ep64_network_rank56_analysis.md)。该文件只包含一段 MoE 前向/反向，不是完整训练 step。已观察到 E0–E3 有工作，反向每 E 的 MTE 8064 行加 LOCAL 128 行合计 8192 行；这只能确认 **4 个有工作专家**。“每卡 4 专家”是当前工作假设，不能排除 8 个本地专家中另 4 个为空，也不能推出真实全局专家数为 256。原源码 SHA、启动配置、收据暂无，完整 shape、模型配置、源码、加载 native、实际 exporter 身份保持 **UNKNOWN**。现有 P1 launcher 固定 8 个本地专家，不能代表这个 trace；不得据此编造数据集、checkpoint 或整网配方。

## 1. 候选与验证顺序

| 产物 | `DEEPEP_MEGAMOE_W8A8_SHARED_ADD_VF` | `DEEPEP_MEGAMOE_W8A8_DX_MTE_PIPELINE` | 目的 |
|---|---:|---:|---|
| B00 | 0 | 0 | 同 SHA、同运行栈的关闭基线 |
| F10 | 1 | 0 | 前向 shared-add VF 候选，保留 routed 结果的 BF16 舍入边界 |
| D01 | 0 | 1 | 反向 dX MTE 两个 16 KiB 行缓冲候选，保持行归属和顺序 |
| C11 | 1 | 1 | 只在 F10、D01 各自精度通过后测试组合，并重新做组合精度 |

两项都是默认关闭的 **构建期开关**，只接受 `0/1`；改变后要构建对应 wheel，运行时设置变量不能改变已安装的设备代码。它们进入普通设备 image，EP64 不依赖 EP8 `_tuned` 入口，候选门控兼容 4/8 个本地专家。`_C.w8a8_shared_add_vf` 和 `_C.w8a8_dx_mte_pipeline` 证明编译能力，不证明真实调用满足 shape/路径门控或已经执行该分支。使用原整网配置前核对实际专家数、shape、路由及保存/重传设置，再对照调用和 trace 检查命中；不将当前工作假设写成已知事实。

正式精度和性能均用 Timer OFF、运行时 launch barrier `0`。Timer 采集从**同一冻结 SHA、同一候选开关、同一依赖**独立构建；其结果只用于诊断，不能替代正式性能样本。一次对照只改变一个候选，barrier OFF/ON 另设诊断 run。

## 2. Linux 环境与源码冻结

以下在原整网的 Linux/Ascend 构建环境执行，不在 Windows 上执行。复用已验证的 Python ≥ 3.11、Torch/torch_npu、CANN 9.2.0 和依赖身份，不升级 SDK。先核对 `set_env.sh`、`ASCEND_HOME_PATH`、`ASCEND_OPP_PATH`、工具和库的实际路径；迁移环境中的旧绝对路径只能在确认同一 SDK 产物后修正任务内副本，不能通过升级共享 SDK 绕过问题。

先激活原整网环境、加载其已核验的 CANN 环境，再执行。`NET_ROOT` 必须是本次新目录；各节点使用相同冻结 SHA。

```bash
set -euo pipefail
export PYTHON=$(command -v python)
export NET_ROOT="/mnt/share/$USER/ep64-network-kernel-r01"
test ! -e "$NET_ROOT"
mkdir -p "$NET_ROOT/tools" "$NET_ROOT/artifacts" "$NET_ROOT/envs"
export DEEPEP_REPO="$NET_ROOT/source"
git clone --no-checkout https://github.com/meng-jia/DeepEP.git "$DEEPEP_REPO"
git -C "$DEEPEP_REPO" fetch origin refs/heads/perf/ep64-network-kernel
export NET_SHA=$(git -C "$DEEPEP_REPO" rev-parse FETCH_HEAD)
git -C "$DEEPEP_REPO" merge-base --is-ancestor \
    7d0dbf56dc0a7c6ae4aff9f9c83523035daf56a1 "$NET_SHA"
git -C "$DEEPEP_REPO" checkout --detach "$NET_SHA"
git -C "$DEEPEP_REPO" diff --quiet HEAD
printf 'source=%s\nbase=%s\n' "$NET_SHA" \
    7d0dbf56dc0a7c6ae4aff9f9c83523035daf56a1 > "$NET_ROOT/source-identity.txt"
sha256sum "$DEEPEP_REPO/dependencies.lock.json" \
    "$DEEPEP_REPO/requirements-build.txt" \
    "$DEEPEP_REPO/experiments/megamoe/scripts/build.sh" \
    "$DEEPEP_REPO/experiments/megamoe/scripts/build.py" >> "$NET_ROOT/source-identity.txt"
cat "$DEEPEP_REPO/requirements-build.txt"
cat "$DEEPEP_REPO/dependencies.lock.json"
```

构建依赖锁在仓库根目录 `requirements-build.txt`，不是 `scripts/requirements-build.txt`。`build.sh` 调用 `build.py`，安装该锁定列表并构建、安装 wheel。SHMEM/CATLASS 由 `dependencies.lock.json` 固定；复用外部 `SHMEM_ROOT`/`CATLASS_ROOT` 时也必须通过原入口的身份核验。不执行 `--rebuild-shmem`，不修改其他任务的 SDK。

保留实际基础环境的包清单和依赖导入结果。精度参考还需要 `cann_ops_nn.clipped_swiglu` 与 `fsdp_turbo.ops.clipped_swiglu`，不能只检查 Torch：

```bash
"$PYTHON" -m pip freeze > "$NET_ROOT/base-pip-freeze.txt"
"$PYTHON" - <<'PY' | tee "$NET_ROOT/base-imports.txt"
import sys, torch, torch_npu, cann_ops_nn, fsdp_turbo
from cann_ops_nn import clipped_swiglu as routed
from fsdp_turbo.ops.clipped_swiglu import clipped_swiglu as shared
assert callable(routed) and callable(shared)
print(sys.version, torch.__version__, torch_npu.__version__)
for module in (torch, torch_npu, cann_ops_nn, fsdp_turbo):
    print(module.__name__, module.__file__)
PY

make_env() {
    local target=$1
    test ! -e "$target"
    "$PYTHON" -m venv --system-site-packages "$target"
    "$PYTHON" -c 'import site; print("\n".join(site.getsitepackages()))' |
        "$target/bin/python" -c 'import pathlib,sys,sysconfig; (pathlib.Path(sysconfig.get_path("purelib"))/"network_parent_env.pth").write_text(sys.stdin.read())'
}
make_env "$NET_ROOT/envs/build"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH
```

## 3. 公用身份检查：core、pybind 与实际设备库

创建一次检查文件。它在添加训练源码路径之前加载 wheel：先核验 `deep_ep`，通过 `require_native` 校验并预载 wheel 的 SHMEM，再加载 MegaMoE。实际映射的设备库必须是当前 wheel 中的 `libmegamoe_kernel.so`；同时记录三个 native/包入口、构建元数据及设备库的路径和 SHA256。

```bash
cat > "$NET_ROOT/tools/native_identity.py" <<'PY'
import hashlib, json, os, pathlib, sys

def preload():
    import torch, torch_npu, deep_ep
    prefix = pathlib.Path(sys.prefix).resolve()
    identity = dict(source=os.environ['NET_SHA'], rank=os.environ.get('RANK'),
                    prefix=str(prefix), torch=torch.__version__, torch_npu=torch_npu.__version__)
    def record(name, filename):
        path = pathlib.Path(filename).resolve()
        if not path.is_relative_to(prefix):
            raise RuntimeError(f'Wrong {name} installation: {path}; expected under {prefix}')
        identity[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return path
    record('deep_ep', deep_ep.__file__)
    from deep_ep._native import require_native
    core = require_native('EP64 network wheel identity')
    record('core', core.__file__)
    from deep_ep_experimental.megamoe import _C
    extension = record('megamoe', _C.__file__)
    metadata = record('build_info', pathlib.Path(deep_ep.__file__).with_name('_build_info.json'))
    info = json.loads(metadata.read_text())
    identity['source_fingerprint'] = info['source_sha256']
    expected = {}
    for name in ('F', 'D', 'TIMER'):
        value = os.environ['NET_EXPECT_' + name]
        if value not in ('0', '1'):
            raise RuntimeError('NET_EXPECT_' + name + ' must be 0 or 1')
        expected[name] = int(value)
    for key, attr, flag in (('F', 'w8a8_shared_add_vf', 'SHARED_ADD_VF'),
                            ('D', 'w8a8_dx_mte_pipeline', 'DX_MTE_PIPELINE')):
        if bool(getattr(_C, attr)) != bool(expected[key]):
            raise RuntimeError(f'Wrong native {attr}')
        if info['megamoe']['w8a8_tuning'][flag] != expected[key]:
            raise RuntimeError(f'Wrong build metadata {flag}')
        identity[attr] = bool(getattr(_C, attr))
    if bool(_C.timer_enabled) != bool(expected['TIMER']):
        raise RuntimeError('Wrong Timer wheel')
    if not callable(_C._set_bench_launch_barrier) or not callable(_C._get_bench_launch_barrier):
        raise RuntimeError('Runtime launch-barrier API missing')
    barrier = os.environ.get('DEEPEP_MEGAMOE_LAUNCH_BARRIER', '0')
    if barrier not in ('0', '1') or bool(_C._get_bench_launch_barrier()) != bool(int(barrier)):
        raise RuntimeError('Wrong runtime launch-barrier state')
    kernel = extension.with_name('libmegamoe_kernel.so').resolve()
    mapped = set()
    for line in pathlib.Path('/proc/self/maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and pathlib.Path(fields[5].removesuffix(' (deleted)')).name == kernel.name:
            if fields[5].endswith(' (deleted)'):
                raise RuntimeError('Loaded device library was deleted')
            mapped.add(pathlib.Path(fields[5]).resolve())
    if mapped != {kernel}:
        raise RuntimeError(f'Wrong actual device library: {mapped}; expected {kernel}')
    record('megamoe_kernel', kernel)
    identity.update(timer=bool(_C.timer_enabled), launch_barrier=bool(_C._get_bench_launch_barrier()))
    print('NETWORK_NATIVE_IDENTITY ' + json.dumps(identity, sort_keys=True), flush=True)
    return identity

if __name__ == '__main__':
    preload()
PY
sha256sum "$NET_ROOT/tools/native_identity.py" >> "$NET_ROOT/source-identity.txt"
```

此检查加载 native 但不初始化通信或运行 kernel。出现路径不符时先解决源码包遮蔽或错误安装，不能删掉检查继续跑；probe 成功也不能替代每个实际训练 worker 的身份日志。

## 4. 构建 B00、F10、D01；组合留到精度之后

下面固定其他历史调优项，产物按 SHA/候选/Timer 模式分目录，拒绝覆盖旧收据。构建节点串行执行，日志保留 `build.sh` 的原始退出码。

```bash
build_one() {
    local variant=$1 f=$2 d=$3 mode=$4 timer=OFF timer_bit=0
    [[ $f =~ ^[01]$ && $d =~ ^[01]$ ]]
    case "$mode" in perf) ;; timer) timer=ON; timer_bit=1 ;; *) return 2 ;; esac
    local out="$NET_ROOT/artifacts/$NET_SHA/$variant/$mode"
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    set +e
    env DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON \
        DEEPEP_MEGAMOE_TIMER="$timer" DEEPEP_MEGAMOE_TIMER_DETAIL=OFF \
        DEEPEP_MEGAMOE_LAUNCH_BARRIER=0 DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=0 \
        DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE=0 DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE=0 \
        DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH=0 DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER=0 \
        DEEPEP_MEGAMOE_W8A8_FORWARD_ORDER=0 DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD=0 \
        DEEPEP_MEGAMOE_W8A8_DATA_STAGES=2 DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS=2 \
        DEEPEP_MEGAMOE_W8A8_SHARED_ADD_VF="$f" DEEPEP_MEGAMOE_W8A8_DX_MTE_PIPELINE="$d" \
        PYTHON="$NET_ROOT/envs/build/bin/python" \
        bash "$DEEPEP_REPO/experiments/megamoe/scripts/build.sh" 2>&1 | tee "$out/build.log"
    local statuses=("${PIPESTATUS[@]}")
    set -e
    printf '%s\n' "${statuses[0]}" > "$out/build.exitcode"
    (( statuses[0] == 0 && statuses[1] == 0 )) || return 1
    local built
    built=$(sed -n 's/^\[BUILD\] Installed: //p' "$out/build.log" | tail -n 1)
    test -f "$built"
    cp -- "$built" "$out/"
    printf '%s\n' "${built##*/}" > "$out/wheel.txt"
    (cd "$out" && sha256sum -- "${built##*/}" > SHA256SUMS)
    cp "$NET_ROOT/source-identity.txt" "$out/"
    env NET_EXPECT_F="$f" NET_EXPECT_D="$d" NET_EXPECT_TIMER="$timer_bit" \
        DEEPEP_MEGAMOE_LAUNCH_BARRIER=0 "$NET_ROOT/envs/build/bin/python" -I \
        "$NET_ROOT/tools/native_identity.py" | tee "$out/native-identity.txt"
}
build_one B00 0 0 perf
build_one F10 1 0 perf
build_one D01 0 1 perf
```

F10、D01 必须分别与 B00 完成实际目标输入的数值/梯度检查，保留全 rank 首个差异及检查范围，然后才执行下面的组合构建；C11 仍须独立精度验证：

```bash
build_one C11 1 1 perf
```

需要解释某个已完成精度检查的候选时，再独立构建对应 Timer 版，例如 F10；不能一边切换 Timer，一边把差异归到候选：

```bash
build_one F10 1 0 timer
```

## 5. 每节点安装，使用原整网 launcher

每节点加载同一已核验环境，设置相同 `NET_ROOT`、`NET_SHA`，复用第 2 节 `make_env`。从 B00 开始，候选各建独立环境；正式运行用 `MODE=perf`，Timer 另开诊断作业。以下变量与选择的产物必须一致：

```bash
export VARIANT=B00 MODE=perf NET_EXPECT_F=0 NET_EXPECT_D=0 NET_EXPECT_TIMER=0
export DEEPEP_MEGAMOE_LAUNCH_BARRIER=0
export NET_ENV="${TMPDIR:-/tmp}/ep64-network-$USER-$NET_SHA-$VARIANT-$MODE"
make_env "$NET_ENV"
artifact="$NET_ROOT/artifacts/$NET_SHA/$VARIANT/$MODE"
(cd "$artifact" && sha256sum -c SHA256SUMS)
"$NET_ENV/bin/python" -m pip install --no-deps --force-reinstall \
    "$artifact/$(cat "$artifact/wheel.txt")"
"$NET_ENV/bin/python" -I "$NET_ROOT/tools/native_identity.py" \
    | tee "$NET_ENV/installed-identity.txt"
```

为避免训练入口再次把 DeepEP 源码插到搜索路径首位，实际 worker 必须在训练框架导入前执行相同预载。原 launcher 使用 Python 文件入口时，可将其入口换为下面的薄包装，`NET_TRAIN_ENTRY` 填**原来那个 Python 文件的绝对路径**；保留原 launcher 的全部训练参数、进程组、dataset、checkpoint、seed、batch、路由和容量设置，只替换解释器与入口：

```bash
cat > "$NET_ROOT/tools/whole_model_worker.py" <<'PY'
import os, pathlib, runpy, sys
tools = pathlib.Path(__file__).resolve().parent
runpy.run_path(str(tools / 'native_identity.py'))['preload']()
entry = pathlib.Path(os.environ['NET_TRAIN_ENTRY']).resolve(strict=True)
sys.argv[0] = str(entry)
sys.path.insert(0, str(entry.parent))
runpy.run_path(str(entry), run_name='__main__')
PY
sha256sum "$NET_ROOT/tools/whole_model_worker.py" >> "$NET_ROOT/source-identity.txt"
```

用 `$NET_ENV/bin/python` 执行原 launcher 的 Python/torchrun 流程，并让它启动上述 worker、传递原入口参数；收集每个实际 rank 的 `NETWORK_NATIVE_IDENTITY`。若原启动方式是 `python -m`、原生框架 runner 或图捕获，不擅自改成这份文件包装，应在原框架最早入口接入同样的预载和身份检查，并单独验证该启动方式。本文不编造新的整网启动命令；原配方暂无，继续记录为 `UNKNOWN`。

## 6. 计时、barrier 诊断与交付

先核对真实全 shape、实际本地专家数、框架源码和 run 身份，使用原整网 launcher 做 B00/F10/D01 精度及同组串行对照；来源未知项保留 `UNKNOWN`，不使用其他机柜历史成绩或 P1 八专家结果作唯一基线。各候选保留输出/输入梯度/路由权重梯度/专家及共享权重梯度的实际检查，区分设备组件正确性、整网一步、性能和训练质量；未执行项写 `NOT_RUN`。

运行时 `DEEPEP_MEGAMOE_LAUNCH_BARRIER=0/1` 默认关闭、在 `_C` 首次导入时读取一次。相同 wheel 可另起新进程做 OFF/ON 诊断，无需重编；不要与 F/D 开关同时改变。它对 W8A8 训练与 BF16 Plan 前/反向在当前计算流提交 SHMEM `barrier_all_on_stream`，要求同一已初始化 SHMEM 域全部 PE 与相应 EP 组匹配、同序参与。`SymmBuffer` 复用已有配置 collective 预检有效状态；之后动态切换仍必须所有 PE 一致。它不保证精确同时入核，不校准跨 rank 时钟，不覆盖 W4A8/W8A8 推理。详细边界见[整网接入配置](../../../docs/train-w8a8-notes/MegaMoE-整网训练接入配置.md)。

分别报告逐 rank 原始融合 kernel Duration、调用 Event、整步时间及其统计方法。step/Event 包含所包围的 barrier 与等待；单融合 kernel Duration 排除独立 barrier。并发核上的事件累计、若干 kernel 的耗时之和、关键路径与整步墙钟不能互换。

整网 MFU 使用实际每步模型有效 FLOPs（与模型、tokens、训练阶段和计算约定一致），除以参与设备总峰值算力乘以同一统计窗口的整步时间；必须记录设备数、精度对应峰值、工作量和计时边界。MoE 单算子 FLOPs/融合 kernel 时间只说明该算子，不能代替整网 MFU。当前缺少完整整步工作量与计时证据，整网 MFU 为 `UNKNOWN`。

归档冻结 SHA、基线 SHA、构建锁和环境身份、每候选 wheel/哈希/构建退出码、实际 core/pybind/device 哈希、门控命中证据、原 launcher/config/输入身份、全 rank 精度结果、原始计时与 Timer、导出器身份、运行退出码及资源释放记录。失败时保留原收据和首个差异，再用 B00 独立环境恢复；不要覆盖旧产物或自动继续 C11。
