"""Tests for tools/check_model_boundaries.py on synthetic checkouts (no build, no GPU), and on this one.

    python -m unittest discover -s tools -p 'test_check_model_boundaries.py'
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_model_boundaries as B  # noqa: E402

FAMILY_HPP = """
#include <string>
namespace strata {
enum class ModelFamily {
    Unknown = 0,
    Qwen4Exp,    ///< Flash-Next, not a ModelFamily::Nothing
    Qwen35Moe,
    Inkling2,
    GigaChat4,
    Qwen35,
};
enum class ModelVariant { Default = 0, Qwen35Dense, Qwen35Qsa, Qwen35QsaMla };
inline ModelFamily model_family_from_arch(const std::string& arch) {
    if (arch == "qwen4exp") return ModelFamily::Qwen4Exp;
    if (arch == "qwen35moe") return ModelFamily::Qwen35Moe;
    if (arch == "inkling2") return ModelFamily::Inkling2;
    if (arch == "gigachat4") return ModelFamily::GigaChat4;
    if (arch == "qwen35") return ModelFamily::Qwen35;
    return ModelFamily::Unknown;
}
inline const char* model_family_arch(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "qwen4exp";
    case ModelFamily::Qwen35Moe:
        return "qwen35moe";
    case ModelFamily::Inkling2: return "inkling2";
    case ModelFamily::GigaChat4: return "gigachat4";
    case ModelFamily::Qwen35: return "qwen35";
    default: return "";
    }
}
inline const char* model_family_title(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp: return "Flash-Next";
    case ModelFamily::Qwen35Moe: return "Qwen3.6";
    case ModelFamily::Inkling2: return "Inkling";
    case ModelFamily::GigaChat4: return "GigaChat4";
    case ModelFamily::Qwen35: return "Qwen3.8-27B";
    default: return "an unknown model";
    }
}
inline const char* model_variant_name(ModelVariant v) {
    switch (v) {
    case ModelVariant::Qwen35Dense: return "qwen35-dense";
    case ModelVariant::Qwen35Qsa: return "qwen35-qsa";
    case ModelVariant::Qwen35QsaMla: return "qwen35-qsa-mla";
    default: return "default";
    }
}
inline const char* model_variant_title(ModelVariant v) {
    switch (v) {
    case ModelVariant::Qwen35Dense: return "Dense";
    case ModelVariant::Qwen35Qsa: return "QSA";
    case ModelVariant::Qwen35QsaMla: return "MLA";
    default: return "";
    }
}
inline bool model_family_runs(ModelFamily f) { return f == ModelFamily::Qwen4Exp; }
}
"""

# qwen35moe and inkling2 dispatched, as today; %(families)s and %(dispatch)s add more
GENERATE_CPP = """
#include "strata/qwen35/engine.hpp"
#if defined(STRATA_HAVE_INKLING2)
#include "strata/inkling2/engine.hpp"
#endif
int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        // --families: see THE FAMILY SWITCH below
        if (std::strcmp(argv[i], "--families") == 0) {
            std::printf("qwen4exp");
#if defined(STRATA_HAVE_QWEN35)
            std::printf(" qwen35moe");
#endif
#if defined(STRATA_HAVE_INKLING2)
            std::printf(" inkling2");
#endif
%(families)s
            std::printf("\\n");
            return 0;
        }
    }
#if defined(STRATA_HAVE_QWEN35) || defined(STRATA_HAVE_INKLING2)%(guard)s
    // **THE FAMILY SWITCH.**  one dispatch per family
    for (int i = 1; i + 1 < argc; ++i) {
        strata::ModelFamily fam = strata::ModelFamily::Unknown;
#if defined(STRATA_HAVE_QWEN35)
        if (fam == strata::ModelFamily::Qwen35Moe) return strata::qwen35::run(argc, argv);
#endif
#if defined(STRATA_HAVE_INKLING2)
        if (fam == strata::ModelFamily::Inkling2) return strata::inkling2::run(argc, argv);
#endif
%(dispatch)s
        break;
    }
#endif
    return 0;
}
"""

CMAKE = """
macro(strata_gpu_engine)
  add_executable(strata-device src/core/device_main.cpp)
  add_executable(strata src/program/generate.cpp)
  add_executable(strata-q36ref src/qwen35/q36ref.cu)
  add_library(strata_qwen35 STATIC src/qwen35/q36_engine.cu)
  add_executable(strata-q36 src/qwen35/q36_main.cpp)
  target_compile_definitions(strata PRIVATE STRATA_HAVE_QWEN35=1)
  # add_executable(strata-commented src/ghost/ghost_main.cpp)
  add_executable(strata-inkling2 src/inkling2/inkling2_main.cpp)
  target_compile_definitions(strata PRIVATE STRATA_HAVE_INKLING2=1)
  add_executable(qwen35_sampling_test src/qwen35/sampling_test.cpp)
%s
endmacro()
"""

KERNELS = """
#pragma once
#include "strata/kernels/gdn.hpp"
// __global__ void k_comment(bool is_mla);
const char* kSource = "__global__ void k_string(bool is_dense) {}";
template <int N, typename T = float, bool WIDE = (N > 4)>
__global__ void __launch_bounds__(576, 2) k_score(const T* __restrict__ q, int qsa_idx, int mla_rank,
                                                 int n_qsa, int n_gdn, bool use_q8, int variant) {
    const int i = threadIdx.x;   // is_mla in a comment
    if (use_q8) { (void) i; }
}
"""


class Repo(unittest.TestCase):
    """A small checkout that passes; a test changes it and looks at what the check says."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="model-boundaries-"))
        self.addCleanup(shutil.rmtree, str(self.root), True)
        self.write("engine/include/strata/artifact/model_family.hpp", FAMILY_HPP)
        self.write("engine/include/strata/kernels/gdn.hpp", "#pragma once\n")
        self.registry()
        for fam, stem, ns in (("qwen35", "q36", "qwen35"), ("inkling2", "inkling2", "inkling2")):
            self.write("engine/include/strata/%s/engine.hpp" % fam, "#pragma once\n")
            self.write("engine/src/%s/%s_main.cpp" % (fam, stem), '#include "strata/%s/engine.hpp"\nint main(int c, char** v) '
                       "{ return strata::%s::run(c, v); }\n" % (fam, ns))
            self.write("engine/src/%s/%s_kernels.cuh" % (fam, stem), KERNELS)
            self.write("engine/src/%s/%s_engine.cu" % (fam, stem), '#include "%s_kernels.cuh"\n#include "strata/%s/engine.hpp"\n'
                       '#include "strata/artifact/model_family.hpp"\n#include <vector>\n' % (stem, fam))
        self.write("engine/src/core/device_main.cpp", "int main() {}\n")

    def write(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def registry(self, cmake="", families="", dispatch="", guard=""):
        self.write("engine/cmake/strata_gpu_engine.cmake", CMAKE % cmake)
        self.write("engine/src/program/generate.cpp", GENERATE_CPP % {"families": families, "dispatch": dispatch, "guard": guard})

    def add_family(self, name, exe):
        self.write("engine/include/strata/%s/engine.hpp" % name, "#pragma once\n")
        self.write("engine/src/%s/%s_main.cpp" % (name, name), "int main(int c, char** v) { return strata::%s::run(c, v); }\n" % name)
        return "  add_executable(%s\n    src/%s/%s_main.cpp)\n" % (exe, name, name)

    def check(self, allow=()):
        bad, allowed, _summary = B.run(str(self.root), allow)
        return [str(v) for v in bad], [str(v) for v in allowed]

    def passes(self, allow=()):
        self.assertEqual(self.check(allow)[0], [])

    def fails(self, *parts, count=1):
        bad, _ = self.check()
        self.assertEqual(len(bad), count, bad)
        for p in parts:
            self.assertTrue(any(p in b for b in bad), (p, bad))

    def cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = B.main(["--root", str(self.root)] + list(args))
        return rc, out.getvalue()


class ValidLayout(Repo):
    def test_passes(self):
        self.passes()
        rc, out = self.cli("--no-allowlist")
        self.assertEqual(rc, 0)
        self.assertIn("model boundaries: ok", out)
        self.assertIn("strata-inkling2, strata-q36", out)

    def test_an_empty_folder_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(B.run(d)[0][0].where, "engine/src")


class Includes(Repo):
    BAD = "[includes] engine/src/inkling2/inkling2_engine.cu:%d: family 'inkling2' includes family 'qwen35'"

    def engine(self, text, rel="engine/src/inkling2/inkling2_engine.cu"):
        self.write(rel, text)

    def test_direct_relative(self):
        self.engine('#include "inkling2_kernels.cuh"\n#include "../qwen35/q36_kernels.cuh"\n')
        self.fails(self.BAD % 2)

    def test_relative_detour(self):
        self.engine('#include "../core/./../qwen35/q36_kernels.cuh"\n')
        self.fails(self.BAD % 1)

    def test_repo_relative_spellings(self):
        for spelling in ("src/qwen35/q36_kernels.cuh", "engine/src/qwen35/q36_kernels.cuh", "qwen35/q36_kernels.cuh",
                         "..\\\\qwen35\\\\q36_kernels.cuh"):
            with self.subTest(spelling):
                self.engine('#include "%s"\n' % spelling)
                self.fails(self.BAD % 1)

    def test_public_header_of_another_family(self):
        self.engine('#include <strata/qwen35/engine.hpp>\n')
        self.fails(self.BAD % 1)

    def test_bare_name_through_an_include_directory(self):
        self.engine('#include "q36_kernels.cuh"\n')
        self.fails(self.BAD % 1)
        self.engine('#include "engine.hpp"\n#include "generated.inc"\n')   # its own, and one the build makes
        self.passes()

    def test_file_that_is_not_there_yet(self):
        self.engine('#include "../qsa27b/generated.cuh"\n')
        self.fails("includes family 'qsa27b'")

    def test_symbolic_link(self):
        try:
            os.symlink(str(self.root / "engine/src/qwen35/q36_kernels.cuh"), str(self.root / "engine/src/inkling2/shim.cuh"))
        except (OSError, NotImplementedError):
            self.skipTest("no symbolic links here")
        self.engine('#include "shim.cuh"\n')
        bad, _ = self.check()
        self.assertTrue(any(self.BAD % 1 in b for b in bad), bad)

    def test_odd_spacing_and_continuation(self):
        self.engine('  #  include \\\n  "../qwen35/q36_kernels.cuh"\n')
        self.fails("includes family 'qwen35'")

    def test_comments_and_strings_do_not_count(self):
        self.engine('// #include "../qwen35/q36_kernels.cuh"\n/*\n#include "../qwen35/q36_kernels.cuh"\n*/\n'
                    'const char* s = R"(\n#include "../qwen35/q36_kernels.cuh"\n)";\nconst char* t = "\\\n#include \\"../qwen35/x\\"";\n')
        self.passes()

    def test_a_comment_after_a_digit_separator_and_an_apostrophe(self):
        self.engine("#error don't\nconst int n = 1'000'000; // it's\n#include \"../qwen35/q36_kernels.cuh\"\n")
        self.fails(self.BAD % 3)

    def test_header_extensions(self):
        for name in ("a.c", "a.cc", "a.cpp", "a.cu", "a.h", "a.hpp", "a.cuh"):
            with self.subTest(name):
                self.write("engine/src/inkling2/" + name, '#include "../qwen35/q36_kernels.cuh"\n')
                self.fails("engine/src/inkling2/%s:1: family 'inkling2' includes family 'qwen35'" % name)
                os.remove(str(self.root / "engine/src/inkling2" / name))

    def test_computed_include(self):
        self.engine('#define OTHER "../qwen35/q36_kernels.cuh"\n#include OTHER\n')
        self.fails("computed #include")

    def test_a_new_directory_is_a_family(self):
        self.write("engine/src/newmodel/new_engine.cu", '#include "../qwen35/q36_kernels.cuh"\n')
        self.fails("family 'newmodel' includes family 'qwen35'")
        self.write("engine/src/newmodel/new_engine.cu", "")
        self.engine('#include "../newmodel/new_engine.cu"\n')
        self.fails("family 'inkling2' includes family 'newmodel'")

    def test_shared_code_and_a_common_trunk_are_free_to_include(self):
        self.write("engine/src/qwen35_common/trunk.cuh", '#include "strata/kernels/gdn.hpp"\n')
        self.write("engine/include/strata/qwen35_common/trunk.hpp", "#pragma once\n")
        self.engine('#include "../qwen35_common/trunk.cuh"\n#include "strata/qwen35_common/trunk.hpp"\n#include "../prefill/gemm.hpp"\n')
        self.passes()

    def test_a_common_trunk_includes_no_family(self):
        self.write("engine/src/qwen35_common/trunk.cuh", '#include "../qwen35/q36_kernels.cuh"\n')
        self.fails("shared trunk 'qwen35_common' includes family 'qwen35'")

    def test_shared_code_includes_no_family(self):
        self.write("engine/src/core/layer.cpp", '#include "strata/qwen35/engine.hpp"\n')
        self.fails("shared code ('core') includes family 'qwen35'")

    def test_the_dispatcher_includes_public_headers_only(self):
        self.write("engine/src/program/extra.cpp", '#include "strata/qwen35/engine.hpp"\n')
        self.passes()
        self.write("engine/src/program/extra.cpp", '#include "../qwen35/q36_kernels.cuh"\n')
        self.fails("shared code ('program') includes family 'qwen35'")

    def test_the_allowlist_does_not_reach_includes(self):
        self.engine('#include "../qwen35/q36_kernels.cuh"\n')
        self.assertEqual(len(self.check(allow={"strata-inkling2", "strata-q36"})[0]), 1 + 2)   # and the two entries are stale

    # ---- ways around the guard (P1-6)
    def test_a_loose_file_is_shared_code(self):
        for rel, where in (("engine/src/bridge.cuh", "engine/src"), ("engine/include/strata/bridge.hpp", "engine/include/strata"),
                           ("engine/include/bridge.hpp", "engine/include"), ("engine/include/other/bridge.hpp", "engine/include/other")):
            with self.subTest(rel):
                self.write(rel, '#include "strata/qwen35/engine.hpp"\n')
                self.fails("%s:1: shared code ('%s') includes family 'qwen35'" % (rel, where))
                os.remove(str(self.root / rel))

    def test_a_loose_file_may_be_included(self):
        self.write("engine/src/util.cuh", "#pragma once\n")
        self.engine('#include "../util.cuh"\n')
        self.passes()

    def test_every_extension_is_read(self):
        for name in ("bridge.ipp", "bridge.def", "bridge.tpp", "bridge.x", "bridge", "bridge.cu.in"):
            with self.subTest(name):
                self.write("engine/src/core/" + name, '#include "../qwen35/q36_kernels.cuh"\n')
                self.engine('#include "../core/%s"\n' % name)
                self.fails("engine/src/core/%s:1: shared code ('core') includes family 'qwen35'" % name)
                os.remove(str(self.root / "engine/src/core" / name))

    def test_an_included_data_file_is_followed(self):
        self.write("engine/src/core/rows.txt", '#include "../qwen35/q36_kernels.cuh"\n')
        self.passes()          # a text file nobody includes is not code
        self.engine('#include "../core/rows.txt"\n')
        self.fails("engine/src/core/rows.txt:1: shared code ('core') includes family 'qwen35'")

    def test_through_a_file_outside_the_engine_sources(self):
        self.write("engine/bench/bridge.hpp", '#include "../src/qwen35/q36_kernels.cuh"\n')
        self.passes()          # a bench of one family
        self.engine('#include "../../bench/bridge.hpp"\n')
        self.fails("engine/bench/bridge.hpp:1: shared code ('engine/bench') includes family 'qwen35'")

    def test_nobody_includes_the_dispatcher(self):
        self.write("engine/src/program/bridge.hpp", '#include "strata/qwen35/engine.hpp"\n')
        for rel in ("engine/src/inkling2/inkling2_engine.cu", "engine/src/qwen35_common/t.cuh", "engine/src/core/t.cpp", "engine/src/adapters/t.cuh"):
            with self.subTest(rel):
                self.write(rel, '#include "../program/bridge.hpp"\n')
                self.fails("%s:1: includes the dispatcher" % rel)
                os.remove(str(self.root / rel))
        self.write("engine/src/program/other.cpp", '#include "bridge.hpp"\n')
        self.write("engine/src/inkling2/inkling2_engine.cu", '#include "strata/program/plan.hpp"\n')   # the public headers are shared
        self.write("engine/include/strata/program/plan.hpp", "#pragma once\n")
        self.passes()

    def test_adapters(self):
        self.write("engine/src/qsa_common/idx.cuh", "#pragma once\n")
        self.write("engine/src/adapters/lora.cuh", '#include "../qsa_common/idx.cuh"\n#include "../core/x.hpp"\n#include "../kernels/cuda/k.cuh"\n'
                   '#include "strata/kernels/gdn.hpp"\n#include "other.cuh"\n#include <vector>\n')
        self.write("engine/src/adapters/other.cuh", "#pragma once\n")
        self.engine('#include "../adapters/lora.cuh"\n')
        self.passes()
        for target, say in (("../qwen35/q36_kernels.cuh", "shared code ('adapters') includes family 'qwen35'"),
                            ("strata/qwen35/engine.hpp", "includes family 'qwen35'"), ("../prefill/gemm.hpp", "an adapter includes engine/src/prefill/gemm.hpp"),
                            ("../util.cuh", "an adapter includes engine/src/util.cuh")):
            with self.subTest(target):
                self.write("engine/src/prefill/gemm.hpp", "#pragma once\n")
                self.write("engine/src/util.cuh", "#pragma once\n")
                self.write("engine/src/adapters/lora.cuh", '#include "%s"\n' % target)
                self.fails(say)

    def test_two_families_share_a_subfamily_common(self):
        self.write("engine/src/qsa_common/idx_kernels.cuh", '#include "../qwen35_common/trunk.cuh"\n')
        self.write("engine/src/qwen35_common/trunk.cuh", "#pragma once\n")
        for fam in ("qsa27b", "qsa27b_mla"):
            self.write("engine/src/%s/e.cu" % fam, '#include "../qsa_common/idx_kernels.cuh"\n')
        self.passes()
        self.write("engine/src/qsa27b_mla/e.cu", '#include "../qsa27b/e.cu"\n')
        self.fails("family 'qsa27b_mla' includes family 'qsa27b'")


class Kernels(Repo):
    def kernel(self, text, rel="engine/src/inkling2/inkling2_hmma.cuh"):
        self.write(rel, text)

    def test_multiline_template_list(self):
        self.kernel("template <int N,\n          typename T = float,\n          bool IS_MLA>   // which model\n"
                    "__global__ void\nk_attn(const T* q, int n) { }\n")
        self.fails("inkling2_hmma.cuh:3: a device function's template parameter names a model identity: IS_MLA")

    def test_multiline_parameter_list(self):
        self.kernel("template <int N>\n__global__ void __launch_bounds__(576, (N >= 3) ? 1 : 2) k_attn(\n    const float* q,\n"
                    "    int n, bool\n    use_dense,\n    int m) {\n}\n")
        self.fails("inkling2_hmma.cuh:5: a device function's parameter names a model identity: use_dense")

    def test_every_listed_name_both_places(self):
        for name in sorted(B.FORBIDDEN_IDENTITY):
            with self.subTest(name):
                self.kernel("__global__ void k(int a, int %s) { }\n" % name)
                self.fails("identity: " + name)
                self.kernel("template <bool %s> __global__ void k(int a) { }\n" % name)
                self.fails("identity: " + name)

    def test_other_spellings_and_families(self):
        for name in ("isMla", "kUseMla", "IsDense", "hasQsa", "is_qwen35moe", "is_gigachat4", "IS_INKLING2", "is_qsa27b"):
            with self.subTest(name):
                self.kernel("__global__ void k(bool %s) { }\n" % name)
                self.fails("identity: " + name)

    def test_stems_inside_a_name(self):
        for name in ("is_mla_layer", "is_dense_model", "isMLALayer", "use_mla_path", "m_is_mla", "layer_is_dense", "IS_MLA_LAYER", "kHasQsaIndexer",
                     "model_kind", "model_arch", "family", "arch"):
            with self.subTest(name):
                self.kernel("__global__ void k(int a, int %s) { }\n" % name)
                self.fails("identity: " + name)
                self.kernel("__global__ void k(int a) {\n    if (cfg.%s) { }\n}\n" % name)
                self.fails(":2: a device function's body names a model identity: " + name)

    def test_bare_flags(self):
        for text, n in (("template <bool MLA>\n__global__ void k(int a) { }\n", 1), ("template <bool DENSE, bool QSA> __global__ void k(int a) { }\n", 2),
                        ("template <int kMla> __global__ void k(int a) { }\n", 1), ("__global__ void k(int a, const bool dense) { }\n", 1),
                        ("__global__ void k(uint8_t qsa, int mla) { }\n", 2), ("__global__ void k(int a) {\n    if constexpr (kMla && X) { }\n}\n", 1),
                        ("__global__ void k(int a) {\n    if (a > 0 && !MLA) { }\n}\n", 1), ("__global__ void k(int a) {\n    const int b = MLA ? 1 : 2;\n}\n", 1),
                        ("__global__ void k(int a) {\n    while (dense) { }\n}\n", 1), ("__global__ void k(int a) {\n    if (mla == 2) { }\n}\n", 1)):
            with self.subTest(text):
                self.kernel(text)
                self.fails(count=n)

    def test_bare_layout_words_are_fine(self):
        self.kernel("template <int N_DENSE>\n__global__ void k(const float* dense, const int* qsa, float* mla, float* __restrict__ mla_out) {\n"
                    "    if (dense[0] > 0 && qsa[1] < 2 && cfg.dense(3)) { mla[0] = f(dense, qsa); }\n}\n")
        self.passes()

    def test_conditions(self):
        for cond in ("#if STRATA_IS_MLA", "#ifdef IS_DENSE", "#ifndef IS_QSA", "#if defined(X) && defined(STRATA_USE_MLA)", "#if MLA", "#ifdef STRATA_DENSE"):
            with self.subTest(cond):
                self.kernel("__global__ void k(int a) {\n%s\n    f();\n#endif\n}\n" % cond)
                self.fails("inkling2_hmma.cuh:2")
                self.kernel("%s\n__global__ void k(int a) { }\n#else\n__global__ void k(int a, int b) { }\n#endif\n" % cond)
                self.fails("inkling2_hmma.cuh:1: an #")
        self.kernel("#if defined(STRATA_HAVE_QSA27B) || STRATA_QSA_SPLITS > 1 || defined(STRATA_DENSE_ROWS)\n__global__ void k(int a) { }\n#endif\n")
        self.passes()

    # ---- __device__ functions and the macros that make one
    HD = "#if defined(__CUDACC__)\n#define STRATA_TEST_HD __host__ __device__ __forceinline__\n#else\n#define STRATA_TEST_HD inline\n#endif\n"

    def test_device_bodies(self):
        self.kernel("static __device__ inline float f(const Cfg* c) {\n    return c->is_mla ? 1.f : 2.f;\n}\n")
        self.fails("inkling2_hmma.cuh:2: a device function's body")
        self.kernel("__host__ __device__ int f() {\n    { int x; }\n    return use_dense_path();\n}\n")
        self.fails("inkling2_hmma.cuh:3")
        self.kernel("__global__ void k(int n) {\n    auto g = [=] __device__ (int i) {\n        return is_qsa_row(i);\n    };\n}\n")
        self.fails("inkling2_hmma.cuh:3")

    def test_macro_qualified_functions(self):
        self.kernel(self.HD + "STRATA_TEST_HD float f(float x, bool is_mla) { return x; }\n", "engine/include/strata/kernels/f.hpp")
        self.fails("f.hpp:6: a device function's parameter names a model identity: is_mla")
        self.kernel(self.HD + "template <bool MLA>\nSTRATA_TEST_HD float f(float x) {\n    return x;\n}\n", "engine/include/strata/kernels/f.hpp")
        self.fails("f.hpp:6: a device function's template parameter")
        self.kernel(self.HD + "inline STRATA_TEST_HD float f(float x) {\n    return kIsDense ? x : 0;\n}\n", "engine/include/strata/kernels/f.hpp")
        self.fails("f.hpp:7: a device function's body")

    def test_a_macro_defined_in_another_file_and_an_alias(self):
        self.write("engine/include/strata/kernels/hd.hpp", self.HD + "#define STRATA_TEST_HD2 STRATA_TEST_HD\n")
        self.kernel("STRATA_TEST_HD2 float f(float x, bool is_mla) { return x; }\n")
        self.fails("inkling2_hmma.cuh:1")

    def test_host_functions_after_a_macro_definition(self):
        host = "inline float host(float x, bool is_mla) { return is_mla ? x : 0; }\n"
        for text in (self.HD + host,                                                          # the definition is not a qualifier of what follows
                     "// #define STRATA_TEST_HD __host__ __device__\n#define STRATA_TEST_HD inline\nSTRATA_TEST_HD " + host[7:],     # only in a comment
                     '#define STRATA_TEST_NAME "__device__"\nSTRATA_TEST_NAME;\n' + host,    # only in a string
                     "#define STRATA_TEST_OTHER(x) other(x)\nSTRATA_TEST_OTHER(1);\n" + host,
                     self.HD + "#undef STRATA_TEST_HD\n" + host,
                     self.HD + "STRATA_TEST_HD float g(float x);\n" + host,
                     self.HD + "STRATA_TEST_HD float g(float x) { return x; }\n" + host):
            with self.subTest(text):
                self.kernel(text, "engine/include/strata/kernels/f.hpp")
                self.passes()

    def test_macros_that_hold_a_whole_function(self):
        self.kernel("#define DEF(NAME, T) \\\n    __global__ void NAME(T* x) { x[0] = 1; }\nDEF(k1, float)\nvoid host(bool is_mla) { if (is_mla) go(); }\n")
        self.passes()
        self.kernel("#define DEF(NAME, T) \\\n    __global__ void NAME(T* x, bool is_mla) { x[0] = 1; }\n")
        self.fails("inkling2_hmma.cuh:2: macro names a model identity: is_mla")
        self.kernel("#define DEF(NAME, F) \\\n    __global__ void NAME(float* x) { if (F) x[0] = 1; }\nDEF(k_mla, STRATA_IS_MLA)\n")
        self.fails("inkling2_hmma.cuh:3: macro argument names a model identity: STRATA_IS_MLA")

    def test_a_body_is_read_to_its_end(self):
        # a `}` in the first column is not the end
        self.kernel("__global__ void k(int n) {\n    for (;;) {\nif (n) {\n}\n}\n    use_mla(n);\n}\n")
        self.fails("inkling2_hmma.cuh:6: a device function's body names a model identity: use_mla")
        # nor is the one in the first of two #if branches
        self.kernel("__global__ void k(int n) {\n#if A\n    f(); }\n#else\n    is_mla(); }\n#endif\nvoid host(bool use_qsa) { }\n")
        self.fails("inkling2_hmma.cuh:5")
        # a brace in a comment, a string or a macro does not count
        self.kernel("__global__ void k(int n) {\n    // }\n    f(\"}\", '}');\n#define END }\n    is_mla();\n#undef END\n}\nvoid host(bool use_qsa) { }\n")
        self.fails("inkling2_hmma.cuh:5")
        # two signatures, one body
        self.kernel("#if A\n__global__ void k(int n) {\n#else\n__global__ void k(int n, int m) {\n#endif\n    use_dense();\n}\nvoid host(bool use_qsa) { }\n")
        self.fails("inkling2_hmma.cuh:6")

    def test_the_type_of_a_parameter(self):
        self.kernel("__global__ void k(int a, strata::ModelVariant v) { }\n")
        self.fails("ModelVariant")

    def test_template_defaults_with_comparisons_braces_and_shifts(self):
        self.kernel("template <int N, bool W = (N > 4), int M = Pick{N}.v, typename V = A<B<int>>, bool IS_DENSE = false>\n"
                    "static __global__ void k(int n) { }\n")
        self.fails("IS_DENSE")

    def test_body_branches(self):
        self.kernel("__global__ void k(const Cfg* c, int n) {\n    for (int i = 0; i < n; ++i) {\n        if (c->is_mla) { f(); }\n    }\n}\n")
        self.fails("inkling2_hmma.cuh:3: a device function's body names a model identity: is_mla")

    def test_device_functions(self):
        self.kernel("template <bool HAS_QSA> __device__ inline void row(int n) { }\n"
                    "static __host__ __device__ int h(bool is_dense) { return 0; }\n")
        self.fails("HAS_QSA", "is_dense", count=2)

    def test_declarations_and_specialisations(self):
        self.kernel("__global__ void k(int n,\n bool is_mla);\ntemplate __global__ void q<true>(int n, bool is_qsa);\n")
        self.fails("k", "is_mla", "is_qsa", count=2)

    def test_layout_and_index_names_are_fine(self):
        self.kernel("template <int N_QSA, int MLA_RANK, bool USE_Q8, bool DENSE_TAIL>\n__global__ void k(const int* qsa_idx, int mla_rank,\n"
                    "    int n_qsa, int n_gdn, int dense_rows, bool use_q8, bool krope_q8, const void* qsa_mask, int qsa_is_first, int variant,\n"
                    "    float mla_scale, int arch_rows, int dense_n, int* qsa) {\n    const bool is_last = n_qsa > 0;\n}\n")
        self.passes()

    def test_host_code_and_comments_are_not_kernels(self):
        self.kernel("// __global__ void k(bool is_mla)\n/* template <bool IS_MLA> __global__ void k(); */\n"
                    'static const char* s = "__global__ void k(bool is_mla)";\n'
                    "template <bool IS_LAST> struct S { };\nvoid launch(bool is_mla) { if (is_mla) go(); }\n"
                    "__global__ void k(int n) { }\n")
        self.passes()

    def test_a_kernel_header_names_none_at_all(self):
        self.kernel("void launch(bool is_mla) { if (is_mla) go(); }\n", "engine/src/inkling2/inkling2_kernels.cuh")
        self.fails("inkling2_kernels.cuh:1: a kernel header names a model identity: is_mla", count=2)

    def test_shared_kernels_count_too(self):
        self.kernel("__global__ void k(bool is_mla) { }\n", "engine/src/kernels/cuda/qsa.cu")
        self.fails("engine/src/kernels/cuda/qsa.cu:1")

    def test_preprocessor_branches_with_uneven_braces(self):
        self.kernel("namespace {\n__global__ void k(int n) {\n#if A\n    if (n) {\n#else\n    while (n) {\n#endif\n    }\n}\n"
                    "void host(bool is_mla) { }\n}\n")
        self.passes()

    def test_the_allowlist_does_not_reach_kernels(self):
        self.kernel("__global__ void k(bool is_mla) { }\n")
        rc, out = self.cli("--no-allowlist")
        self.assertEqual(rc, 1)
        self.assertIn("FAIL [kernels]", out)
        self.assertEqual(len(self.check(allow={"strata-inkling2"})[0]), 2)   # and a stale entry


class RegistryCheck(Repo):
    GIGA = {"families": '#if defined(STRATA_HAVE_GIGACHAT4)\n            std::printf(" gigachat4");\n#endif\n',
            "dispatch": "#if defined(STRATA_HAVE_GIGACHAT4)\n        if (fam == strata::ModelFamily::GigaChat4) return strata::gigachat4::run(argc, argv);\n#endif\n",
            "guard": " || defined(STRATA_HAVE_GIGACHAT4)"}
    DEFINE = "  target_compile_definitions(strata PRIVATE STRATA_HAVE_%s=1)\n"

    def test_undispatched_executable(self):
        self.registry(cmake=self.add_family("gigachat4", "strata-gigachat4"))
        self.fails("strata-gigachat4", "does not dispatch to gigachat4::run")

    def test_allowlist_and_no_allowlist(self):
        self.registry(cmake=self.add_family("gigachat4", "strata-gigachat4") + self.add_family("qsa27b", "strata-qsa27b"))
        saved = B.LEGACY_DISPATCH_ALLOWLIST
        self.addCleanup(setattr, B, "LEGACY_DISPATCH_ALLOWLIST", saved)
        B.LEGACY_DISPATCH_ALLOWLIST = {"strata-gigachat4", "strata-qsa27b"}
        rc, out = self.cli()
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("allowed (legacy)"), 2)
        rc, out = self.cli("--no-allowlist")
        self.assertEqual(rc, 1)
        self.assertEqual([line.split()[2] for line in out.splitlines() if line.startswith("FAIL")], ["strata-gigachat4:", "strata-qsa27b:"])
        B.LEGACY_DISPATCH_ALLOWLIST = frozenset()
        self.assertEqual(self.cli()[0], 1)

    def test_the_empty_allowlist_changes_nothing(self):
        self.assertEqual(B.LEGACY_DISPATCH_ALLOWLIST, frozenset())
        self.assertEqual(self.cli(), self.cli("--no-allowlist"))                                  # clean
        self.registry(cmake=self.add_family("gigachat4", "strata-gigachat4"))
        self.assertEqual(self.cli(), self.cli("--no-allowlist"))                                  # and with a violation
        self.assertEqual(self.cli()[0], 1)
        self.assertNotIn("allowed (legacy)", self.cli()[1])

    def test_the_allowlist_takes_no_new_name(self):
        self.registry(cmake=self.add_family("newmodel", "strata-newmodel"))
        self.fails("engine/src/newmodel is not in FAMILY_MODELS", "does not dispatch to newmodel::run", count=2)
        self.assertEqual(self.cli("--no-allowlist")[0], 1)

    def test_a_ghost_in_the_allowlist(self):
        bad, _ = self.check(allow={"strata-ghost"})
        self.assertEqual(len(bad), 1, bad)
        self.assertIn("strata-ghost: is in LEGACY_DISPATCH_ALLOWLIST and is no family executable", bad[0])
        bad, _ = self.check(allow={"strata-device"})    # a helper is not one either
        self.assertEqual(len(bad), 1, bad)

    def test_the_allowlist_covers_no_dispatch_and_nothing_else(self):
        allow = {"strata-gigachat4"}
        cmake = self.add_family("gigachat4", "strata-gigachat4")
        self.registry(cmake=cmake)
        self.assertEqual(self.check(allow)[0], [])
        self.registry(cmake=cmake, **self.GIGA)                                   # compiled out: broken, not legacy
        self.assertTrue(any("compiled out" in b for b in self.check(allow)[0]), self.check(allow))
        self.registry(cmake=cmake + self.DEFINE % "GIGACHAT4", dispatch=self.GIGA["dispatch"], guard=self.GIGA["guard"])   # not listed
        self.assertTrue(any("does not list" in b for b in self.check(allow)[0]), self.check(allow))
        self.registry(cmake=cmake.replace("gigachat4/gigachat4_main", "nosuch/gigachat4_main"))    # not a family's directory at all
        self.assertTrue(any("neither a known helper" in b for b in self.check(allow)[0]), self.check(allow))

    def test_a_wired_family_passes_and_its_allowlist_entry_is_stale(self):
        self.registry(cmake=self.add_family("gigachat4", "strata-gigachat4") + self.DEFINE % "GIGACHAT4", **self.GIGA)
        self.passes()
        bad, _ = self.check(allow={"strata-gigachat4"})
        self.assertEqual(len(bad), 1)
        self.assertIn("remove it from LEGACY_DISPATCH_ALLOWLIST", bad[0])

    def test_dispatch_compiled_out(self):
        self.registry(cmake=self.add_family("gigachat4", "strata-gigachat4"), **self.GIGA)
        self.fails("compiled out")

    def test_not_listed_by_families(self):
        self.registry(cmake=self.add_family("gigachat4", "strata-gigachat4") + self.DEFINE % "GIGACHAT4", dispatch=self.GIGA["dispatch"],
                      guard=self.GIGA["guard"])
        bad, _ = self.check()
        self.assertTrue(any("does not list \"gigachat4\"" in b for b in bad), bad)

    def test_families_lists_what_is_not_built(self):
        self.registry(families='            std::printf(" gigachat4");\n')
        bad, _ = self.check()
        self.assertTrue(bad and all("`strata --families` lists" in b for b in bad), bad)

    def test_families_drifts_when_one_family_is_left_out(self):
        # right with every family built, wrong without Inkling
        self.write("engine/src/program/generate.cpp", (GENERATE_CPP % {"families": "", "dispatch": "", "guard": ""}).replace(
            '#if defined(STRATA_HAVE_INKLING2)\n            std::printf(" inkling2");\n#endif', '            std::printf(" inkling2");'))
        bad, _ = self.check()
        self.assertTrue(any("STRATA_HAVE_QWEN35, `strata --families` lists {inkling2 qwen35moe qwen4exp}" in b for b in bad), bad)

    # ---- variants (P2-1, P2-2)
    def variants(self, body, classify=True):
        cmake = (self.add_family("qwen27b_dense", "strata-qwen27b") + self.add_family("qsa27b", "strata-qsa27b")
                 + self.add_family("gigachat4", "strata-gigachat4") + self.DEFINE % "QWEN27B" + self.DEFINE % "GIGACHAT4")
        self.registry(cmake=cmake, guard=" || defined(STRATA_HAVE_QWEN27B) || defined(STRATA_HAVE_GIGACHAT4)",
                      families='#ifdef STRATA_HAVE_QWEN27B\n            std::printf(" qwen35");\n#endif\n' + self.GIGA["families"],
                      dispatch=(self.CLASSIFY if classify else "") + "#ifdef STRATA_HAVE_QWEN27B\n" + body + "#endif\n" + self.GIGA["dispatch"])

    CLASSIFY = ("        strata::ModelVariant variant;\n        std::string err;\n"
                "        if (strata::classify_model(argv[i + 1], fam, variant, err) == strata::ModelCheck::Refused) return 2;\n")
    DENSE = "        if (variant == strata::ModelVariant::Qwen35Dense) return strata::qwen27b_dense::run(argc, argv);\n"
    QSA = ("        if (variant == strata::ModelVariant::Qwen35Qsa || variant == strata::ModelVariant::Qwen35QsaMla)\n"
           "            return strata::qsa27b::run(argc, argv);\n")

    def test_variants_by_comparison(self):
        self.variants(self.DENSE + self.QSA)
        self.passes()
        self.variants("        if (fam == strata::ModelFamily::Qwen35) {\n" + self.DENSE + self.QSA + "        }\n")
        self.passes()
        self.variants("        if (fam == strata::ModelFamily::Qwen35 && strata::ModelVariant::Qwen35Dense == variant) {\n"
                      "            return strata::qwen27b_dense::run(argc, argv);\n        } else if (variant == strata::ModelVariant::Qwen35Qsa) {\n"
                      "            return strata::qsa27b::run(argc, argv);\n        } else if (variant == strata::ModelVariant::Qwen35QsaMla) {\n"
                      "            return strata::qsa27b::run(argc, argv);\n        }\n")
        self.passes()

    def test_variants_by_case(self):
        self.variants("        if (fam == strata::ModelFamily::Qwen35) {\n            switch (variant) {\n"
                      "            case strata::ModelVariant::Qwen35Dense: return strata::qwen27b_dense::run(argc, argv);\n"
                      "            case strata::ModelVariant::Qwen35Qsa:\n            case strata::ModelVariant::Qwen35QsaMla: return strata::qsa27b::run(argc, argv);\n"
                      "            default: return 2;\n            }\n        }\n")
        self.passes()

    def test_a_variant_nobody_runs(self):
        self.variants(self.DENSE + self.QSA.replace(" || variant == strata::ModelVariant::Qwen35QsaMla", ""))
        self.fails("ModelFamily::Qwen35 is dispatched, and ModelVariant::Qwen35QsaMla to no engine")

    def test_a_variant_dispatch_needs_classify_model(self):
        self.variants(self.DENSE + self.QSA, classify=False)
        self.fails("THE FAMILY SWITCH dispatches on a ModelVariant, and does not call classify_model")

    def outside(self, code):
        p = self.root / "engine/src/program/generate.cpp"
        text = GENERATE_CPP % {"families": "", "dispatch": "", "guard": ""}
        self.write("engine/src/program/generate.cpp", text.replace("    return 0;\n}\n", code + "    return 0;\n}\n"))
        self.assertIn(code, p.read_text(encoding="utf-8"))

    def test_an_engine_run_outside_the_switch(self):
        self.outside("    if (argc > 9) return strata::inkling2::run(argc, argv);\n")
        self.fails("inkling2::run outside THE FAMILY SWITCH")
        self.outside("    auto f = &strata::qwen35::run;\n")                # not called, but taken
        self.fails("qwen35::run outside THE FAMILY SWITCH")
        self.outside("    return other::run(argc, argv);\n")                # nobody's engine
        self.passes()
        self.outside("    // strata::inkling2::run(argc, argv)\n")
        self.passes()

    def test_using_hides_an_engine(self):
        for code in ("    using namespace strata::inkling2;\n", "    using strata::inkling2::run;\n", "    namespace e = strata::qwen35;\n"):
            with self.subTest(code):
                self.outside(code)
                bad, _ = self.check()
                self.assertTrue(any("hides which engine a call runs" in b for b in bad), bad)
        self.outside("    using namespace strata::core;\n")
        self.passes()

    def test_not_equal_is_not_a_dispatch(self):
        self.variants(self.DENSE.replace("==", "!=") + self.QSA)
        bad, _ = self.check()
        self.assertTrue(any("`!= ModelVariant::Qwen35Dense`" in b for b in bad), bad)
        self.variants("        if (fam != strata::ModelFamily::Inkling2 && variant == strata::ModelVariant::Qwen35Dense) return strata::qwen27b_dense::run(argc, argv);\n" + self.QSA)
        bad, _ = self.check()
        self.assertTrue(any("`!= ModelFamily::Inkling2`" in b for b in bad), bad)
        self.variants("        if (fam != strata::ModelFamily::Unknown && fam == strata::ModelFamily::Qwen35) {\n" + self.DENSE + self.QSA + "        }\n")
        self.passes()

    def test_negation_else_and_default_are_not_a_dispatch(self):
        for body, say in ((self.DENSE.replace("(variant", "(!(variant").replace("Dense)", "Dense))") + self.QSA, "a negated condition"),
                          (self.DENSE + "        else return strata::qsa27b::run(argc, argv);\n", "a bare `else`"),
                          (self.DENSE + "        else { return strata::qsa27b::run(argc, argv); }\n", "a bare `else`"),
                          ("        switch (variant) {\n        case strata::ModelVariant::Qwen35Dense: return strata::qwen27b_dense::run(argc, argv);\n"
                           "        default: return strata::qsa27b::run(argc, argv);\n        }\n", "`default:`")):
            with self.subTest(say):
                self.variants(body)
                bad, _ = self.check()
                self.assertTrue(any(say in b for b in bad), bad)

    def test_the_wrong_engine(self):
        self.variants(self.DENSE.replace("qwen27b_dense::run", "gigachat4::run") + self.QSA)
        bad, _ = self.check()
        self.assertTrue(any("is on ModelFamily::Qwen35, and engine/src/gigachat4 runs ModelFamily::GigaChat4" in b for b in bad), bad)
        self.variants(self.DENSE.replace("qwen27b_dense::run", "qsa27b::run") + self.QSA)
        bad, _ = self.check()
        self.assertTrue(any("is on ModelVariant::Qwen35Dense, and engine/src/qsa27b runs" in b for b in bad), bad)
        self.variants(self.DENSE.replace("Qwen35Dense", "Qwen35Nope") + self.QSA)
        bad, _ = self.check()
        self.assertTrue(any("ModelVariant::Qwen35Nope, which" in b for b in bad), bad)

    def test_a_family_with_variants_by_its_family_alone(self):
        self.variants("        if (fam == strata::ModelFamily::Qwen35) return strata::qsa27b::run(argc, argv);\n")
        bad, _ = self.check()
        self.assertTrue(any("ModelFamily::Qwen35 has variants" in b for b in bad), bad)

    def test_no_condition_at_all(self):
        self.registry(cmake=self.add_family("gigachat4", "strata-gigachat4") + self.DEFINE % "GIGACHAT4", guard=self.GIGA["guard"],
                      families=self.GIGA["families"],
                      dispatch=self.GIGA["dispatch"].replace("if (fam == strata::ModelFamily::GigaChat4) return", "return"))
        bad, _ = self.check()
        self.assertTrue(any("no ModelFamily / ModelVariant" in b for b in bad), bad)

    def test_two_families_on_one_engine(self):
        self.registry(cmake=self.add_family("gigachat4", "strata-gigachat4") + self.DEFINE % "GIGACHAT4", guard=self.GIGA["guard"],
                      families=self.GIGA["families"], dispatch=self.GIGA["dispatch"].replace(
                          "(fam == strata::ModelFamily::GigaChat4)", "(fam == strata::ModelFamily::GigaChat4 || fam == strata::ModelFamily::Inkling2)"))
        bad, _ = self.check()
        self.assertTrue(any("several families" in b for b in bad), bad)

    def test_every_combination_of_macros(self):
        # right with both, with one and with none of the two new families; wrong with STRATA_HAVE_QWEN35 and one of them only
        self.variants(self.DENSE + self.QSA)
        p = self.root / "engine/src/program/generate.cpp"
        text = p.read_text(encoding="utf-8")
        self.assertEqual(text.count('#ifdef STRATA_HAVE_QWEN27B\n            std::printf(" qwen35");'), 1)
        p.write_text(text.replace('#ifdef STRATA_HAVE_QWEN27B\n            std::printf(" qwen35");',
                                  "#if defined(STRATA_HAVE_QWEN27B) && !(defined(STRATA_HAVE_INKLING2) && defined(STRATA_HAVE_QWEN35) && "
                                  '!defined(STRATA_HAVE_GIGACHAT4))\n            std::printf(" qwen35");'), encoding="utf-8")
        bad, _ = self.check()
        self.assertTrue(any("built with STRATA_HAVE_INKLING2, STRATA_HAVE_QWEN27B, STRATA_HAVE_QWEN35," in b for b in bad), bad)

    def test_public_macros_of_a_linked_library(self):
        lib = self.add_family("gigachat4", "strata-gigachat4") + "  target_compile_definitions(strata_gigachat4 %s STRATA_HAVE_GIGACHAT4=1)\n"
        self.registry(cmake=lib % "PUBLIC" + "  target_link_libraries(strata PRIVATE strata_gigachat4)\n", **self.GIGA)
        self.passes()
        self.registry(cmake=lib % "INTERFACE" + "  target_link_libraries(mid PUBLIC strata_gigachat4)\n  target_link_libraries(strata PRIVATE mid)\n", **self.GIGA)
        self.passes()
        for cmake in (lib % "PRIVATE" + "  target_link_libraries(strata PRIVATE strata_gigachat4)\n",   # not propagated
                      lib % "PUBLIC",                                                                  # not linked
                      lib % "PUBLIC" + "  target_link_libraries(mid PRIVATE strata_gigachat4)\n  target_link_libraries(strata PRIVATE mid)\n"):
            with self.subTest(cmake):
                self.registry(cmake=cmake, **self.GIGA)
                self.fails("compiled out")

    # ---- errors of the model check that nobody sees (P1-1)
    CHECK = ("        strata::ModelVariant variant;\n        std::string err;\n"
             "        const strata::ModelCheck check = strata::classify_model(argv[i + 1], fam, variant, err);\n")
    REFUSE = "        if (check == strata::ModelCheck::Refused) { std::fprintf(stderr, \"strata: %s\\n\", err.c_str()); return 2; }\n"

    def test_the_refusal_is_returned(self):
        self.variants(self.CHECK + self.REFUSE + self.DENSE + self.QSA, classify=False)
        self.passes()
        self.variants(self.CHECK + self.REFUSE.replace("{ std::fprintf", "{\n            std::fprintf").replace("return 2; }", "return 2;\n        }") + self.DENSE + self.QSA, classify=False)
        self.passes()
        self.variants("        std::string err;\n        switch (strata::classify_model(argv[i + 1], fam, variant, err)) {\n"
                      "        case strata::ModelCheck::Refused: std::fprintf(stderr, \"%s\", err.c_str()); return 2;\n        default: break;\n        }\n" + self.DENSE + self.QSA, classify=False)
        self.passes()

    def test_the_refusal_is_ignored(self):
        for body in (self.CHECK, self.CHECK + self.REFUSE.replace(" return 2;", ""), self.CHECK + self.REFUSE.replace("Refused", "Unreadable"),
                     self.CHECK + self.REFUSE.replace("return 2", "return 0")):
            with self.subTest(body):
                self.variants(body + self.DENSE + self.QSA, classify=False)
                self.fails("nothing returns 2 on ModelCheck::Refused")

    def test_a_catch_that_swallows(self):
        for handler in ("{ }", "{\n            // nothing to do\n        }", "{ (void) 0; }", "{ err = \"x\"; }", "{ return 0; }", "{ break; }",
                        "{ std::fprintf(stderr, \"strata: x\\n\"); }"):
            for call in ("strata::classify_model(argv[i + 1], fam, variant, err) == strata::ModelCheck::Refused",
                         "!strata::model_variant(strata::GgufModel::open(argv[i + 1]), variant, err)"):
                with self.subTest((handler, call)):
                    self.variants("        try {\n            if (%s) return 2;\n        } catch (const std::exception&) %s\n" % (call, handler) + self.DENSE + self.QSA)
                    bad, _ = self.check()
                    self.assertTrue(any("a catch that does not return an error" in b for b in bad), bad)

    def test_the_second_catch_counts(self):
        self.variants("        try {\n            if (!strata::model_variant(m, variant, err)) return 2;\n        } catch (const std::bad_alloc&) { return 2; }\n"
                      "        catch (...) { }\n" + self.DENSE + self.QSA)
        self.fails("a catch that does not return an error")

    def test_a_catch_that_says_so(self):
        for handler in ("{ std::fprintf(stderr, \"strata: %s\\n\", e.what()); return 2; }", "{ throw; }", "{ std::exit(2); }", "{ return EXIT_FAILURE; }"):
            with self.subTest(handler):
                self.variants("        try {\n            if (!strata::model_variant(m, variant, err)) return 2;\n        } catch (const std::exception& e) %s\n"
                              % handler + self.DENSE + self.QSA)
                self.passes()

    def test_an_answer_that_is_not_used(self):
        for call in ("        strata::classify_model(argv[i + 1], fam, variant, err);\n", "        (void) strata::model_variant(m, variant, err);\n"):
            with self.subTest(call):
                self.variants(call + self.REFUSE + self.DENSE + self.QSA)
                bad, _ = self.check()
                self.assertTrue(any("is not used" in b for b in bad), bad)

    def test_the_old_catch_around_model_family_stays_legal(self):
        self.variants("        try {\n            fam = strata::model_family(strata::GgufFile(argv[i + 1]));\n        } catch (const std::exception&) {\n        }\n"
                      + self.DENSE + self.QSA)
        self.passes()

    def test_unregistered_family(self):
        self.registry(cmake=self.add_family("newmodel", "strata-newmodel") + self.DEFINE % "NEW", guard=" || defined(STRATA_HAVE_NEW)",
                      dispatch="#if defined(STRATA_HAVE_NEW)\n        if (fam == strata::ModelFamily::NewModel) return strata::newmodel::run(argc, argv);\n#endif\n")
        bad, _ = self.check()
        self.assertTrue(any("ModelFamily::NewModel, which" in b for b in bad), bad)
        self.assertTrue(any("engine/src/newmodel is not in FAMILY_MODELS" in b for b in bad), bad)

    def test_a_main_that_runs_another_namespace(self):
        cmake = self.add_family("gigachat4", "strata-gigachat4") + self.DEFINE % "GIGACHAT4"
        self.write("engine/src/gigachat4/gigachat4_main.cpp", "int main(int c, char** v) { return strata::qwen35::run(c, v); }\n")
        self.registry(cmake=cmake, **self.GIGA)
        bad, _ = self.check()
        self.assertTrue(any("runs qwen35::run, and its directory is engine/src/gigachat4" in b for b in bad), bad)

    def test_header_tables_that_disagree(self):
        for a, b, say in (('if (arch == "qwen35") return ModelFamily::Qwen35;', "", "ModelFamily::Qwen35 has no architecture"),
                          ('case ModelFamily::Qwen35: return "qwen35";', "", "model_family_arch(ModelFamily::Qwen35) is missing"),
                          ('case ModelFamily::GigaChat4: return "gigachat4";', 'case ModelFamily::GigaChat4: return "gigachat";', 'is "gigachat"'),
                          ('case ModelFamily::Qwen35: return "Qwen3.8-27B";', "", "has no title"),
                          ('case ModelVariant::Qwen35Qsa: return "QSA";', "", "missing from model_variant_title"),
                          ("Qwen35Qsa, Qwen35QsaMla }", "Qwen35Qsa, Qwen35QsaMla, Elsewhere }", "does not start with a ModelFamily's name")):
            with self.subTest(say):
                self.assertEqual(FAMILY_HPP.count(a), 1)
                self.write("engine/include/strata/artifact/model_family.hpp", FAMILY_HPP.replace(a, b))
                bad, _ = self.check()
                self.assertTrue(any(say in x for x in bad), bad)

    def test_unknown_executable(self):
        self.registry(cmake="  add_executable(strata-thing src/core/thing_main.cpp)\n")
        self.fails("strata-thing is neither a known helper")

    def test_a_family_main_under_any_executable_name(self):
        self.registry(cmake=self.add_family("gigachat4", "giga"))
        self.fails("giga", "does not dispatch")

    def test_executable_in_another_cmake_file(self):
        self.write("engine/cmake/more.cmake", self.add_family("gigachat4", "strata-gigachat4"))
        self.fails("strata-gigachat4")

    def test_missing_files_are_not_a_pass(self):
        for rel in ("engine/cmake/strata_gpu_engine.cmake", "engine/src/program/generate.cpp",
                    "engine/include/strata/artifact/model_family.hpp"):
            with self.subTest(rel):
                p = self.root / rel
                text = p.read_text(encoding="utf-8")
                p.unlink()
                bad, _ = self.check()
                self.assertTrue(any(rel in b and "not found" in b for b in bad), bad)
                self.write(rel, text)

    def test_missing_marks_are_not_a_pass(self):
        text = GENERATE_CPP % {"families": "", "dispatch": "", "guard": ""}
        self.write("engine/src/program/generate.cpp", text.replace("THE FAMILY SWITCH", "the switch"))
        self.fails("no block marked")
        self.write("engine/src/program/generate.cpp", text.replace('"--families"', '"--kinds"'))
        self.fails("no `--families` block")


class Flags(Repo):
    def test_shared_code_has_no_model_flag(self):
        for rel in ("engine/src/qwen35_common/trunk.hpp", "engine/src/adapters/loop.cu", "engine/include/strata/qwen35_common/x.hpp"):
            for text in ("bool is_mla = false;\n", "#define IS_MLA 1\n", "// is_mla\n", "if (m.is_dense) {}\n", "int kIS_QSA;\n"):
                with self.subTest(rel=rel, text=text):
                    self.write(rel, text)
                    bad, _ = self.check()
                    self.assertTrue(any(b.startswith("[flags] %s:1: shared code has" % rel) for b in bad), bad)
            self.write(rel, "int mla_rank, qsa_idx, full_attn;\n")
            self.passes()

    def test_a_family_keeps_the_lines_it_has(self):
        n = B.FLAG_LINES["qsa27b"]
        self.write("engine/src/qsa27b/a.cu", "if (m->is_mla) x();\n" * (n - 1))
        self.write("engine/src/qsa27b/b.cuh", "// is_mla, is_mla\n")          # a line counts once, in whatever file
        self.passes()
        self.write("engine/src/qsa27b/c.hpp", "bool is_mla;\n")
        self.fails("[flags] engine/src/qsa27b/c.hpp:1: engine/src/qsa27b has %d lines with is_mla, at most %d" % (n + 1, n))
        self.assertEqual(self.cli()[0], 1)

    def test_other_families_are_not_counted(self):
        self.write("engine/src/inkling2/host.cpp", "bool is_mla;\n")
        self.passes()


class Preprocessor(unittest.TestCase):
    def test_values(self):
        on = {"STRATA_HAVE_A"}
        for expr, want in (("defined(STRATA_HAVE_A)", True), ("defined STRATA_HAVE_B", False), ("!defined(STRATA_HAVE_B)", True),
                           ("defined(STRATA_HAVE_A) && defined(STRATA_HAVE_B)", False), ("defined(STRATA_HAVE_B) || defined(STRATA_HAVE_A)", True),
                           ("defined(_WIN32)", None), ("defined(_WIN32) && defined(STRATA_HAVE_B)", False), ("defined(_WIN32) || defined(STRATA_HAVE_A)", True),
                           ("!(defined(_WIN32) || defined(STRATA_HAVE_A))", False), ("0", False), ("1", True), ("STRATA_X >= 2", None),
                           ("__has_include(<x.h>)", None), ("", None)):
            with self.subTest(expr):
                self.assertIs(B.pp_eval(expr, on), want)

    def live(self, text, on):
        return B.only_live(text, text, set(on)).split()

    def test_branches(self):
        t = "a\n#if defined(STRATA_HAVE_A) && defined(STRATA_HAVE_B)\nboth\n#elif defined(STRATA_HAVE_A)\nonly_a\n#else\nnone\n#endif\nz\n"
        self.assertEqual(self.live(t, ["STRATA_HAVE_A", "STRATA_HAVE_B"]), ["a", "both", "z"])
        self.assertEqual(self.live(t, ["STRATA_HAVE_A"]), ["a", "only_a", "z"])
        self.assertEqual(self.live(t, []), ["a", "none", "z"])
        self.assertEqual(self.live("#ifdef _WIN32\nw\n#else\nl\n#endif\n#ifndef STRATA_HAVE_A\nn\n#endif\n", ["STRATA_HAVE_A"]), ["w", "l"])


class ThisRepository(unittest.TestCase):
    def test_the_allowlist_is_empty(self):
        # literally: no name may come back
        self.assertEqual(set(B.LEGACY_DISPATCH_ALLOWLIST), set())

    def test_the_flag_lines_only_shrink(self):
        self.assertEqual(set(B.FLAG_LINES), {"qsa27b"})
        self.assertLessEqual(B.FLAG_LINES["qsa27b"], 13)

    @unittest.skipUnless(os.path.isdir(os.path.join(B.ROOT, "engine", "src")), "engine/ is not in this checkout")
    def test_nothing_is_left(self):
        for allow in (B.LEGACY_DISPATCH_ALLOWLIST, ()):
            bad, allowed, _ = B.run(B.ROOT, allow)
            self.assertEqual([str(v) for v in bad], [])
            self.assertEqual(allowed, [])

    @unittest.skipUnless(os.path.isdir(os.path.join(B.ROOT, "engine", "src", "qsa27b")), "engine/ is not in this checkout")
    def test_the_flag_lines_are_the_ones_there_are(self):
        tree = B.Tree(B.ROOT)
        families = tree.families()
        n = 0
        for rel in tree.sources():
            if B.owner(rel, families) == ("family", "qsa27b"):
                n += sum(bool(B._MLA_FLAG.search(line)) for line in tree.text(rel).split("\n"))
        self.assertEqual(n, B.FLAG_LINES["qsa27b"])    # a line that went is taken off the number, too

    @unittest.skipUnless(os.path.isdir(os.path.join(B.ROOT, "engine", "src")), "engine/ is not in this checkout")
    def test_the_rules_page_agrees(self):
        with open(os.path.join(B.ROOT, "docs", "MODEL_ADDITION_RULES.md"), encoding="utf-8") as f:
            page = f.read()
        rule2 = page.split("## Rule 2", 1)[1].split("## Rule 3", 1)[0]
        for name in sorted({n for n in B.FORBIDDEN_IDENTITY if not n.isupper()} | B._WORDS):
            self.assertTrue("`%s`" % name in rule2, name)
        for name in sorted(set(B.FAMILY_MODELS)) + ["engine/src/{adapters,core,kernels}/"]:
            self.assertTrue(name in page, name)
        self.assertEqual({"adapters", "core", "kernels"}, B.ADAPTER_TARGETS)
        shared = page.split("engine/src/{", 1)[1].split("}", 1)[0]
        self.assertEqual(set(shared.split(",")), B.SHARED_DIRS - {"program", B.ADAPTERS})


class TheRulesPage(Repo):
    """The compliant switch of docs/MODEL_ADDITION_RULES.md, as generate.cpp's: it passes, and it does so because of its parts."""
    @unittest.skipUnless(os.path.isfile(os.path.join(B.ROOT, "docs", "MODEL_ADDITION_RULES.md")), "docs/ is not in this checkout")
    def setUp(self):
        super().setUp()
        with open(os.path.join(B.ROOT, "docs", "MODEL_ADDITION_RULES.md"), encoding="utf-8") as f:
            blocks = [b.split("```", 1)[0] for b in f.read().split("```cpp\n")[1:]]
        found = [b for b in blocks if "THE FAMILY SWITCH" in b]
        self.assertEqual(len(found), 1)
        self.example = found[0]

    def use(self, example):
        cmake = "".join(self.add_family(d, e) for d, e in (("gigachat4", "strata-gigachat4"), ("qwen27b_dense", "strata-qwen27b"), ("qsa27b", "strata-qsa27b")))
        cmake += "".join(RegistryCheck.DEFINE % m for m in ("GIGACHAT4", "QWEN27B_DENSE", "QSA27B"))
        self.registry(cmake=cmake)
        text = (self.root / "engine/src/program/generate.cpp").read_text(encoding="utf-8")
        a = text.index("#if defined(STRATA_HAVE_QWEN35) || defined(STRATA_HAVE_INKLING2)\n    // **THE FAMILY SWITCH")
        b = text.index("    return 0;\n}", a)
        listed = ('#if defined(STRATA_HAVE_GIGACHAT4)\n            std::printf(" gigachat4");\n#endif\n'
                  '#if defined(STRATA_HAVE_QWEN27B_DENSE) || defined(STRATA_HAVE_QSA27B)\n            std::printf(" qwen35");\n#endif\n            std::printf("\\n");')
        text = (text[:a] + example + text[b:]).replace('            std::printf("\\n");', listed)
        self.write("engine/src/program/generate.cpp", text)

    def test_it_passes(self):
        self.use(self.example)
        self.passes()

    def test_its_parts_are_needed(self):
        for a, b, say in (("        return 2;\n    }\n#if defined(STRATA_HAVE_QWEN35)", "    }\n#if defined(STRATA_HAVE_QWEN35)", "nothing returns 2 on ModelCheck::Refused"),
                          (" || variant == strata::ModelVariant::Qwen35QsaMla", "", "ModelVariant::Qwen35QsaMla to no engine"),
                          ("variant == strata::ModelVariant::Qwen35Dense", "variant != strata::ModelVariant::Qwen35Dense", "`!= ModelVariant::Qwen35Dense`"),
                          ("strata::gigachat4::run", "strata::qsa27b::run", "engine/src/qsa27b runs ModelFamily::Qwen35")):
            with self.subTest(say):
                self.assertEqual(self.example.count(a), 1, a)
                self.use(self.example.replace(a, b))
                bad, _ = self.check()
                self.assertTrue(any(say in x for x in bad), bad)


if __name__ == "__main__":
    unittest.main()
