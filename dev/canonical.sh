# source dev/canonical.sh: dev/env.sh plus the canonical v2 CPU environment (docs/GATES_RS.md section 3).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
