# Exp 10 SNAP environment (source me). Everything lives on local /lfs so nothing depends on AFS/Kerberos after launch.
export EXP10_HOST=${EXP10_HOST:-$(hostname -s)}
export JR1_STATE_ROOT=${JR1_STATE_ROOT:-/lfs/$EXP10_HOST/0/brando9/ut_exp10}
export JR1_CODE=$JR1_STATE_ROOT/code
export GPU_SKU=${GPU_SKU:-H200}            # SNAP skampere2 = NVIDIA H200 (Hopper, sm_90, same arch as Sherlock H100_SXM5)
export JR1_EVAL_BACKEND=hf
export XDG_CACHE_HOME=$JR1_STATE_ROOT/cache PIP_CACHE_DIR=$JR1_STATE_ROOT/cache/pip TRITON_CACHE_DIR=$JR1_STATE_ROOT/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$JR1_STATE_ROOT/cache/inductor TMPDIR=$JR1_STATE_ROOT/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$JR1_STATE_ROOT"/{cache,tmp,logs}
source "$JR1_CODE/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock/env.sh"
source "$JR1_SH/common.sh"
export EXP10_DIR=$JR1_CODE/experiments/10_lr_matched_controls_snap_start_13Dec2026
