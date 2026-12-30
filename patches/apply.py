#!/usr/bin/env python3
# Idempotent source patches for the resolved Swift package checkouts (run by build.sh after package resolution).
# 1) mlx-swift 0.33: the JIT instantiation of attention_nax_dsplit passes a BV template argument the kernel does
#    not have, so masked/causal attention with head size 256 fails to compile on M5 (NAX) GPUs.
import os, stat, sys
root = sys.argv[1] if len(sys.argv) > 1 else ".xcbuild/SourcePackages/checkouts"
p = os.path.join(root, "mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/jit_kernels.cpp")
if not os.path.exists(p):
    sys.exit(0)
s = open(p).read()
old = '''        get_template_definition(
            lib_name,
            split_d ? "attention_nax_dsplit" : "attention_nax",
            get_type_string(q.dtype()),
            bq,
            bk,
            bd,
            bv,
            wm,
            wn,
            get_type_string(m.dtype())));'''
new = '''        // ComfyUI-Swift patch: attention_nax_dsplit has no BV template parameter (BV == BD)
        (split_d ? get_template_definition(
                       lib_name, "attention_nax_dsplit", get_type_string(q.dtype()),
                       bq, bk, bd, wm, wn, get_type_string(m.dtype()))
                 : get_template_definition(
                       lib_name, "attention_nax", get_type_string(q.dtype()),
                       bq, bk, bd, bv, wm, wn, get_type_string(m.dtype()))));'''
if "ComfyUI-Swift patch: attention_nax_dsplit" in s:
    sys.exit(0)
if old not in s:
    print("patches/apply.py: mlx jit_kernels.cpp changed upstream, patch not applied (check if still needed)", file=sys.stderr)
    sys.exit(1)
os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)
open(p, "w").write(s.replace(old, new))
print("patches/apply.py: mlx attention_nax_dsplit fix applied")
