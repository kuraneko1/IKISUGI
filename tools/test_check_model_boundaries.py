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
enum class ModelVariant { Default = 0, Qwen35Dense, Qwen35Qsa };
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
    default: return "default";
    }
}
inline const char* model_variant_title(ModelVariant v) {
    switch (v) {
    case ModelVariant::Qwen35Dense: return "Dense";
    case ModelVariant::Qwen35Qsa: return "QSA";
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
                                                 int n_qsa, int n_gdn, bool use_q8, bool is_qsa_layer_first) {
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
        rc, out = self.cli()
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


class Kernels(Repo):
    def kernel(self, text, rel="engine/src/inkling2/inkling2_hmma.cuh"):
        self.write(rel, text)

    def test_multiline_template_list(self):
        self.kernel("template <int N,\n          typename T = float,\n          bool IS_MLA>   // which model\n"
                    "__global__ void\nk_attn(const T* q, int n) { }\n")
        self.fails("inkling2_hmma.cuh:3: template parameter names a model identity: IS_MLA")

    def test_multiline_parameter_list(self):
        self.kernel("template <int N>\n__global__ void __launch_bounds__(576, (N >= 3) ? 1 : 2) k_attn(\n    const float* q,\n"
                    "    int n, bool\n    use_dense,\n    int m) {\n}\n")
        self.fails("inkling2_hmma.cuh:5: parameter names a model identity: use_dense")

    def test_every_listed_name_both_places(self):
        for name in sorted(B.FORBIDDEN_IDENTITY):
            with self.subTest(name):
                self.kernel("__global__ void k(int a, int %s) { }\n" % name)
                self.fails("identity: " + name)
                self.kernel("template <bool %s> __global__ void k(int a) { }\n" % name)
                self.fails("identity: " + name)

    def test_other_spellings_and_families(self):
        for name in ("isMla", "kUseMla", "IsDense", "hasQsa", "is_qwen35moe", "is_gigachat4", "IS_INKLING2", "use_qsa27b"):
            with self.subTest(name):
                self.kernel("__global__ void k(bool %s) { }\n" % name)
                self.fails("identity: " + name)

    def test_the_type_of_a_parameter(self):
        self.kernel("__global__ void k(int a, strata::ModelVariant v) { }\n")
        self.fails("ModelVariant")

    def test_template_defaults_with_comparisons_braces_and_shifts(self):
        self.kernel("template <int N, bool W = (N > 4), int M = Pick{N}.v, typename V = A<B<int>>, bool IS_DENSE = false>\n"
                    "static __global__ void k(int n) { }\n")
        self.fails("IS_DENSE")

    def test_body_branches(self):
        self.kernel("__global__ void k(const Cfg* c, int n) {\n    for (int i = 0; i < n; ++i) {\n        if (c->is_mla) { f(); }\n    }\n}\n")
        self.fails("inkling2_hmma.cuh:3: kernel body names a model identity: is_mla")

    def test_device_functions(self):
        self.kernel("template <bool HAS_QSA> __device__ inline void row(int n) { }\n"
                    "static __host__ __device__ int h(bool is_dense) { return 0; }\n")
        self.fails("HAS_QSA", "is_dense", count=2)

    def test_declarations_and_specialisations(self):
        self.kernel("__global__ void k(int n,\n bool is_mla);\ntemplate __global__ void q<true>(int n, bool is_qsa);\n")
        self.fails("k", "is_mla", "is_qsa", count=2)

    def test_layout_and_index_names_are_fine(self):
        self.kernel("template <int N_QSA, int MLA_RANK, bool USE_Q8, bool DENSE_TAIL>\n__global__ void k(const int* qsa_idx, int mla_rank,\n"
                    "    int n_qsa, int n_gdn, int dense_rows, bool use_q8, bool krope_q8, const void* qsa_mask, int qsa_is_first,\n"
                    "    float mla_scale, int arch_rows) {\n    const bool is_last = n_qsa > 0;\n}\n")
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
        rc, out = self.cli()
        self.assertEqual(rc, 1)
        self.assertIn("FAIL [kernels]", out)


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
        B.LEGACY_DISPATCH_ALLOWLIST = {}
        self.assertEqual(self.cli()[0], 1)

    def test_the_allowlist_takes_no_new_name(self):
        self.registry(cmake=self.add_family("newmodel", "strata-newmodel"))
        self.assertEqual(self.cli()[0], 1)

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

    def test_variants_dispatch_to_their_own_binaries(self):
        cmake = self.add_family("qwen27b_dense", "strata-qwen27b") + self.add_family("qsa27b", "strata-qsa27b") + self.DEFINE % "QWEN27B"
        self.registry(cmake=cmake, guard=" || defined(STRATA_HAVE_QWEN27B)",
                      families='#ifdef STRATA_HAVE_QWEN27B\n            std::printf(" qwen35");\n#endif\n',
                      dispatch="#ifdef STRATA_HAVE_QWEN27B\n        switch (variant) {\n"
                               "        case strata::ModelVariant::Qwen35Dense: return strata::qwen27b_dense::run(argc, argv);\n"
                               "        case strata::ModelVariant::Qwen35Qsa: return strata::qsa27b::run(argc, argv);\n"
                               "        default: break;\n        }\n#endif\n")
        self.passes()

    def test_unregistered_family(self):
        self.registry(cmake=self.add_family("newmodel", "strata-newmodel") + self.DEFINE % "NEW", guard=" || defined(STRATA_HAVE_NEW)",
                      dispatch="#if defined(STRATA_HAVE_NEW)\n        if (fam == strata::ModelFamily::NewModel) return strata::newmodel::run(argc, argv);\n#endif\n")
        bad, _ = self.check()
        self.assertTrue(any("ModelFamily::NewModel, which" in b for b in bad), bad)

    def test_header_tables_that_disagree(self):
        for a, b, say in (('if (arch == "qwen35") return ModelFamily::Qwen35;', "", "ModelFamily::Qwen35 has no architecture"),
                          ('case ModelFamily::Qwen35: return "qwen35";', "", "model_family_arch(ModelFamily::Qwen35) is missing"),
                          ('case ModelFamily::GigaChat4: return "gigachat4";', 'case ModelFamily::GigaChat4: return "gigachat";', 'is "gigachat"'),
                          ('case ModelFamily::Qwen35: return "Qwen3.8-27B";', "", "has no title"),
                          ('case ModelVariant::Qwen35Qsa: return "QSA";', "", "missing from model_variant_title"),
                          ("Qwen35Dense, Qwen35Qsa }", "Qwen35Dense, Qwen35Qsa, Elsewhere }", "does not start with a ModelFamily's name")):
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
        return B.only_live(text, B.live_spans(text, set(on))).split()

    def test_branches(self):
        t = "a\n#if defined(STRATA_HAVE_A) && defined(STRATA_HAVE_B)\nboth\n#elif defined(STRATA_HAVE_A)\nonly_a\n#else\nnone\n#endif\nz\n"
        self.assertEqual(self.live(t, ["STRATA_HAVE_A", "STRATA_HAVE_B"]), ["a", "both", "z"])
        self.assertEqual(self.live(t, ["STRATA_HAVE_A"]), ["a", "only_a", "z"])
        self.assertEqual(self.live(t, []), ["a", "none", "z"])
        self.assertEqual(self.live("#ifdef _WIN32\nw\n#else\nl\n#endif\n#ifndef STRATA_HAVE_A\nn\n#endif\n", ["STRATA_HAVE_A"]), ["w", "l"])


class ThisRepository(unittest.TestCase):
    @unittest.skipUnless(os.path.isdir(os.path.join(B.ROOT, "engine", "src")), "engine/ is not in this checkout")
    def test_only_the_allowlisted_debt_is_left(self):
        bad, allowed, _ = B.run(B.ROOT, B.LEGACY_DISPATCH_ALLOWLIST)
        self.assertEqual([str(v) for v in bad], [])
        self.assertEqual({v.name for v in allowed}, set(B.LEGACY_DISPATCH_ALLOWLIST))
        strict, none, _ = B.run(B.ROOT)
        self.assertEqual({v.name for v in strict}, set(B.LEGACY_DISPATCH_ALLOWLIST))
        self.assertEqual(none, [])


if __name__ == "__main__":
    unittest.main()
