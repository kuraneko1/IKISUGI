#!/usr/bin/env python3
"""Model boundary check: the mechanical part of docs/MODEL_ADDITION_RULES.md.  Python 3.8+, standard library only, no build.

    python tools/check_model_boundaries.py                  exit 1 on a violation that is not in LEGACY_DISPATCH_ALLOWLIST
    python tools/check_model_boundaries.py --no-allowlist   exit 1 on any violation: the allowlist is not applied
    python tools/check_model_boundaries.py --root DIR       check another checkout

  1  includes   a model family's directory (engine/src/<family>/, engine/include/strata/<family>/) never includes a file of
                another family's.  Code the families share (engine/src/<trunk>_common/ and the SHARED_DIRS) never includes a
                family's; only engine/src/program/ may include a family's public header, to dispatch to it.
  2  kernels    no __global__ / __device__ template or function parameter list, and no kernel body, names a model identity
                (FORBIDDEN_IDENTITY: is_mla, ModelFamily, ...); a *_kernels.cuh file does not name one anywhere.
  3  registry   every standalone family executable of the CMake files (strata-<family>) is dispatched by THE FAMILY SWITCH in
                engine/src/program/generate.cpp, its family is registered in engine/include/strata/artifact/model_family.hpp,
                and `strata --families` lists exactly the architectures the switch dispatches, with any set of families built.

Checks 1 and 2 have no allowlist.  Check 3's lists binaries by name (LEGACY_DISPATCH_ALLOWLIST) and only shrinks: an entry
whose executable is dispatched is itself a violation.  Text is read with comments and string literals blanked, all #if branches included.
Exit 0 = clean, 1 = a violation.
"""
import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Standalone family executables that existed before the rules and are not wired into THE FAMILY SWITCH yet.  This list only
# shrinks; a new executable never goes in (docs/MODEL_ADDITION_RULES.md, rule 6).
LEGACY_DISPATCH_ALLOWLIST = {
    "strata-gigachat4",  # engine/src/gigachat4: reached only by its own binary; `strata` has no STRATA_HAVE_GIGACHAT4 dispatch
    "strata-qsa27b",     # engine/src/qsa27b: reached only by its own binary; no dispatch on ModelFamily::Qwen35 / ModelVariant
}

# engine/src/<dir> that every family may include from.  Any other directory is a family unless its name ends in _common.
SHARED_DIRS = {"artifact", "core", "quant", "prefill", "kernels", "plan", "program", "spec", "ngram", "platform", "image",
               "split", "hip_compat"}
COMMON_SUFFIX = "_common"
KNOWN_FAMILIES = {"qwen35", "inkling2", "gigachat4", "qsa27b", "qwen27b_dense"}   # families even while a directory is absent

# strata* executables that are not a model family's engine
NON_FAMILY_EXECUTABLES = {"strata", "strata-device", "strata-load", "strata-concurrent", "strata-overlap", "strata-q36ref",
                          "strata-gguf", "strata-dequant", "strata-plan"}

FORBIDDEN_IDENTITY = {
    "is_dense", "is_qsa", "is_mla", "has_qsa", "has_mla", "use_qsa", "use_mla", "use_dense",
    "ModelFamily", "ModelVariant", "model_family", "model_variant", "is_qwen35", "is_gigachat",
    "IS_DENSE", "IS_QSA", "IS_MLA", "HAS_QSA", "HAS_MLA", "USE_QSA", "USE_MLA", "USE_DENSE",
}
# the same names in another spelling (isMla, kUseMla, IsDense) and the same question about another model (is_inkling2)
_FORBIDDEN_PLAIN = {n.replace("_", "").lower() for n in FORBIDDEN_IDENTITY}
_FORBIDDEN_FAMILY = re.compile(r"^(?:is|has|use)(?:qwen|gigachat|inkling|qsa27b)\w*$")

SOURCE_EXT = (".c", ".cc", ".cpp", ".cxx", ".cu", ".h", ".hh", ".hpp", ".cuh", ".inc", ".inl")
CMAKE_MAIN = "engine/cmake/strata_gpu_engine.cmake"
GENERATE = "engine/src/program/generate.cpp"
FAMILY_HEADER = "engine/include/strata/artifact/model_family.hpp"
SWITCH_MARK = "THE FAMILY SWITCH"
QUALIFIER = re.compile(r"\b__(?:global|device)__\b")
IDENT = re.compile(r"\b[A-Za-z_]\w*")


class Violation:
    def __init__(self, check, where, what, name=""):
        self.check, self.where, self.what, self.name = check, where, what, name   # name: the executable (check 3 only)

    def __str__(self):
        return "[%s] %s: %s" % (self.check, self.where, self.what)


# ------------------------------------------------------------------------------------------------------------- text

_LEX = re.compile(
    r"""(?P<comment>//(?:\\\r?\n|[^\n])*|/\*.*?(?:\*/|\Z))"""
    r"""|(?P<raw>\b(?:u8|u|U|L)?R"(?P<delim>[^()\\\s]{0,16})\(.*?\)(?P=delim)")"""
    r"""|(?P<string>"(?:[^"\\\n]|\\(?:\r?\n|.))*"?)"""
    r"""|(?P<char>(?<![0-9A-Za-z_])(?:u8|u|U|L)?'(?:[^'\\\n]|\\.)*'?)""", re.S)


def _spaces(s):
    return re.sub(r"[^\n]", " ", s)


def without_comments(text):
    """The text with its comments blanked: same length, same lines."""
    return _LEX.sub(lambda m: _spaces(m.group()) if m.group("comment") is not None else m.group(), text)


def code_only(text):
    """The text with comments and the insides of string and character literals blanked: same length, same lines."""
    def blank(m):
        s = m.group()
        if m.group("comment") is not None or len(s) < 3:
            return _spaces(s) if m.group("comment") is not None else s
        return s[0] + _spaces(s[1:-1]) + s[-1]
    return _LEX.sub(blank, text)


def line_of(text, pos):
    return text.count("\n", 0, pos) + 1


def match_brace(code, start):
    """The position after the bracket that closes the one at `start`; the end of the text when none does."""
    pairs = {"{": "}", "(": ")"}
    o, c = code[start], pairs[code[start]]
    depth = 0
    for m in re.compile("[%s%s]" % (re.escape(o), re.escape(c))).finditer(code, start):
        depth += 1 if m.group() == o else -1
        if depth == 0:
            return m.end()
    return len(code)


class Tree:
    """The files of a checkout, read once."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.real = os.path.realpath(self.root)
        self._text, self._code = {}, {}

    def path(self, rel):
        return os.path.join(self.root, *rel.split("/"))

    def exists(self, rel):
        return os.path.isfile(self.path(rel))

    def text(self, rel):
        if rel not in self._text:
            with open(self.path(rel), encoding="utf-8", errors="replace", newline="") as f:
                self._text[rel] = f.read()
        return self._text[rel]

    def code(self, rel):
        if rel not in self._code:
            self._code[rel] = code_only(self.text(rel))
        return self._code[rel]

    def sources(self, top):
        out = []
        for base, dirs, files in os.walk(self.path(top)):
            dirs.sort()
            for name in sorted(files):
                if name.endswith(SOURCE_EXT):
                    out.append(os.path.relpath(os.path.join(base, name), self.root).replace(os.sep, "/"))
        return out

    def subdirs(self, top):
        p = self.path(top)
        return sorted(d for d in os.listdir(p) if os.path.isdir(os.path.join(p, d))) if os.path.isdir(p) else []

    def families(self):
        """The family directories of engine/src: every directory that is neither shared nor a <trunk>_common (a directory
        nobody classified is a family, so it cannot become shared code by accident)."""
        found = {d for d in self.subdirs("engine/src") if d not in SHARED_DIRS and not d.endswith(COMMON_SUFFIX)
                 and not d.startswith(".")}
        return found | KNOWN_FAMILIES


# ------------------------------------------------------------------------------------------------- 1: family includes

INCLUDE = re.compile(r"^[ \t]*#[ \t]*include(?:_next)?\b(?:[ \t]|\\\r?\n)*", re.M)
INCLUDE_ROOTS = ("engine/include", "engine/src", "engine", "")


def owner(rel, families):
    """Whose file this is: ("family", name), ("common", name), ("shared", name) or None."""
    parts = rel.split("/")
    if parts[:2] == ["engine", "src"] and len(parts) > 3:
        d = parts[2]
    elif parts[:3] == ["engine", "include", "strata"] and len(parts) > 4:
        d = parts[3]
    else:
        return None
    if d.endswith(COMMON_SUFFIX):
        return ("common", d)
    return ("family", d) if d in families else ("shared", d)


def resolve_include(tree, rel, target, quoted, families):
    """The repository path an #include names, or None for a file outside the repository (a system header)."""
    target = target.replace("\\", "/")
    if os.path.isabs(target):
        bases = [target]
    else:
        here = [os.path.dirname(rel)] if quoted else []
        bases = [os.path.normpath(os.path.join(b, target)).replace(os.sep, "/") for b in here + list(INCLUDE_ROOTS)]
    for b in bases:
        full = b if os.path.isabs(b) else tree.path(b)
        if os.path.isfile(full):
            real = os.path.realpath(full)   # a symbolic link is the file it points at
            if real.startswith(tree.real + os.sep):
                return os.path.relpath(real, tree.real).replace(os.sep, "/")
            return None
    if os.path.isabs(target):
        return None
    mine = owner(rel, families)
    for fam in sorted(families, key=lambda f: (mine != ("family", f), f)):   # through an -I of a family's directory, its own first
        for b in ("engine/src/%s/%s" % (fam, target), "engine/include/strata/%s/%s" % (fam, target)):
            if tree.exists(b):
                return b
    for b in bases:   # not there (generated, or a typo): judged by the path it spells
        own = owner(b, families)
        if own and own[0] in ("family", "common"):
            return b
    return None


def includes_of(tree, rel):
    """(line, target or None for a computed include, quoted?) of every #include."""
    text, code = without_comments(tree.text(rel)), tree.code(rel)
    for m in INCLUDE.finditer(code):
        rest = re.compile(r'"([^"\n]+)"|<([^>\n]+)>').match(text, m.end())
        if rest:
            yield line_of(code, m.start()), rest.group(1) or rest.group(2), rest.group(1) is not None
        else:
            yield line_of(code, m.start()), None, False


def check_includes(tree):
    out = []
    families = tree.families()
    for rel in tree.sources("engine/src") + tree.sources("engine/include/strata"):
        own = owner(rel, families)
        if own is None:
            continue
        kind, name = own
        for line, target, quoted in includes_of(tree, rel):
            where = "%s:%d" % (rel, line)
            if target is None:
                if kind != "shared":
                    out.append(Violation("includes", where, "a computed #include cannot be checked; name the file"))
                continue
            dest = resolve_include(tree, rel, target, quoted, families)
            theirs = owner(dest, families) if dest else None
            if theirs is None or theirs[0] != "family" or theirs == own:
                continue
            if kind == "family":
                why = "family '%s' includes family '%s' (%s)" % (name, theirs[1], dest)
            elif kind == "common":
                why = "shared trunk '%s' includes family '%s' (%s)" % (name, theirs[1], dest)
            elif rel.startswith("engine/src/program/") and dest.startswith("engine/include/strata/"):
                continue   # the dispatcher and a family's public header
            else:
                why = "shared code ('%s') includes family '%s' (%s)" % (name, theirs[1], dest)
            out.append(Violation("includes", where, why))
    return out


# --------------------------------------------------------------------------------------------------- 2: kernel purity

def forbidden(ident):
    if ident in FORBIDDEN_IDENTITY:
        return True
    plain = re.sub(r"^k(?=[A-Z])", "", ident).replace("_", "").lower()
    return plain in _FORBIDDEN_PLAIN or _FORBIDDEN_FAMILY.match(plain) is not None


def declaration_end(code, pos):
    """Where the declaration that goes on at `pos` ends: its `{` or `;` outside parentheses."""
    depth = 0
    for m in re.compile(r"[(){};]").finditer(code, pos):
        c = m.group()
        if c == "(":
            depth += 1
        elif c == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            return m.start()
    return len(code)


def template_end(code, pos):
    """The position after the `>` that closes the template parameter list whose `<` is at `pos`."""
    angle = paren = 0
    for m in re.compile(r"[<>(){};]|->|\[\[|\]\]").finditer(code, pos):
        c = m.group()
        if c in "({":
            paren += 1
        elif c in ")}":
            paren -= 1
            if paren < 0:
                return m.start()
        elif paren == 0 and c == "<":
            angle += 1
        elif paren == 0 and c == ">":
            angle -= 1
            if angle == 0:
                return m.end()
        elif paren == 0 and c == ";":
            return m.start()
    return len(code)


def kernel_regions(code):
    """(what, start, end) of every piece of a file the kernel rule reads: template lists of kernels, signatures, bodies."""
    for m in re.compile(r"\btemplate\s*<").finditer(code):
        end = template_end(code, m.end() - 1)
        if QUALIFIER.search(code, end, declaration_end(code, end)):
            yield "template parameter", m.start(), end
    done = 0
    for m in QUALIFIER.finditer(code):
        if m.start() < done:   # __host__ __device__, or a qualifier inside the part already read
            continue
        end = declaration_end(code, m.end())
        yield "parameter", m.start(), end
        done = end
        if end < len(code) and code[end] == "{" and m.group() == "__global__":
            stop = match_brace(code, end)
            col0 = re.compile(r"^\}", re.M).search(code, end)   # #if branches may leave the braces uneven
            yield "kernel body", end, min(stop, col0.end()) if col0 else stop


def check_kernels(tree):
    out, count = [], 0
    for rel in tree.sources("engine/src") + tree.sources("engine/include/strata"):
        code = tree.code(rel)
        seen = set()

        def look(what, start, end):
            for m in IDENT.finditer(code, start, end):
                if forbidden(m.group()) and m.start() not in seen:
                    seen.add(m.start())
                    out.append(Violation("kernels", "%s:%d" % (rel, line_of(code, m.start())),
                                         "%s names a model identity: %s" % (what, m.group())))
        if "__global__" in code or "__device__" in code:
            count += len(re.findall(r"\b__global__\b", code))
            for what, start, end in kernel_regions(code):
                look(what, start, end)
        if rel.endswith("_kernels.cuh"):
            look("a kernel header", 0, len(code))
    return out, count


# ------------------------------------------------------------------------------------------------------- 3: registry

def cmake_commands(text):
    """(command, [arguments]) of a CMake file, comments dropped."""
    text = re.sub(r"#\[(=*)\[.*?\]\1\]", lambda m: _spaces(m.group()), text, flags=re.S)
    text = re.sub(r'("(?:[^"\\]|\\.)*")|#[^\n]*', lambda m: m.group(1) or "", text)
    for m in re.compile(r"\b([A-Za-z_]\w*)[ \t]*\(").finditer(text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        args = [a or b for a, b in re.findall(r'"((?:[^"\\]|\\.)*)"|([^\s()"]+)', text[m.end():i - 1])]
        yield m.group(1).lower(), args


class Executable:
    def __init__(self, name, family, main):
        self.name, self.family, self.main = name, family, main   # family: its directory name; main: the main source or ""


def family_executables(tree, out):
    """The standalone family executables of the CMake files, and the macros `strata` is compiled with."""
    families = tree.families()
    files = [CMAKE_MAIN, "engine/CMakeLists.txt"]
    for base, dirs, names in os.walk(tree.path("engine/cmake")):
        dirs.sort()
        files += sorted(os.path.relpath(os.path.join(base, n), tree.root).replace(os.sep, "/") for n in names if n.endswith(".cmake"))
    exes, macros = {}, set()
    for rel in dict.fromkeys(files):
        if not tree.exists(rel):
            if rel == CMAKE_MAIN:
                out.append(Violation("registry", rel, "not found"))
            continue
        for cmd, args in cmake_commands(tree.text(rel)):
            if cmd == "target_compile_definitions" and args[:1] == ["strata"]:
                macros |= {a.split("=")[0] for a in args[1:] if a.startswith("STRATA_HAVE_")}
            if cmd != "add_executable" or not args or args[0] in NON_FAMILY_EXECUTABLES:
                continue
            main = [(m.group(1), m.group(0)) for a in args[1:] for m in [re.search(r"\bsrc/(\w+)/(?:[\w.-]+/)*[\w.-]+$", a)]
                    if m and m.group(1) in families]
            named_main = [x for x in main if re.search(r"_main\.\w+$", x[1])]
            if named_main or (args[0].startswith("strata-") and main):
                fam, src = (named_main or main)[0]
                exes[args[0]] = Executable(args[0], fam, "engine/" + src if tree.exists("engine/" + src) else "")
            elif args[0].startswith("strata-"):
                out.append(Violation("registry", rel, "executable %s is neither a known helper (NON_FAMILY_EXECUTABLES) nor built "
                                     "from a family directory" % args[0], args[0]))
    return exes, macros


_PP_TOKEN = re.compile(r"\s*(defined\s*\(\s*\w+\s*\)|defined\s+\w+|\w+|&&|\|\||!=|==|>=|<=|!|\(|\)|[<>+\-*/%])")


def pp_eval(expr, defined):
    """An #if expression with only STRATA_HAVE_* macros known: True, False, or None (it depends on something else)."""
    toks, i = [], 0
    while i < len(expr):
        m = _PP_TOKEN.match(expr, i)
        if not m:
            if expr[i:].strip():
                return None
            break
        toks.append(m.group(1))
        i = m.end()
    pos = [0]

    class Bad(Exception):
        pass

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        t = peek()
        pos[0] += 1
        return t

    def unary():
        t = take()
        if t is None:
            raise Bad()
        if t == "!":
            v = unary()
            return None if v is None else not v
        if t == "(":
            v = either()
            if take() != ")":
                raise Bad()
        elif t.startswith("defined"):
            name = re.findall(r"\w+", t)[1]
            v = name in defined if name.startswith("STRATA_HAVE_") else None
        elif t.isdigit():
            v = int(t) != 0
        elif re.match(r"[A-Za-z_]\w*$", t):
            v = t in defined if t.startswith("STRATA_HAVE_") else None
        else:
            raise Bad()
        if peek() not in (None, "&&", "||", ")"):   # an arithmetic or comparison expression
            raise Bad()
        return v

    def both():
        v = unary()
        while peek() == "&&":
            take()
            w = unary()
            v = False if v is False or w is False else (None if v is None or w is None else True)
        return v

    def either():
        v = both()
        while peek() == "||":
            take()
            w = both()
            v = True if v is True or w is True else (None if v is None or w is None else False)
        return v

    try:
        v = either()
        return v if pos[0] == len(toks) else None
    except Bad:
        return None


_PP_LINE = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*?)(?<!\\)$", re.M | re.S)


def live_spans(code, defined):
    """The (start, end) spans of the code that can be compiled with exactly the STRATA_HAVE_* macros in `defined`."""
    spans, stack, at, live = [], [], 0, True
    for m in _PP_LINE.finditer(code):
        if live:
            spans.append((at, m.start()))
        at = m.end()
        word, expr = m.group(1), m.group(2).replace("\\\n", " ").replace("\\\r\n", " ")
        if word in ("if", "ifdef", "ifndef"):
            if word != "if":
                names = re.findall(r"\w+", expr)
                expr = ("!" if word == "ifndef" else "") + "defined(%s)" % (names[0] if names else "_")
            v = pp_eval(expr, defined)
            stack.append([live, v is True])          # [the outside is live, a branch is taken for sure]
            live = live and v is not False
        elif stack and word in ("elif", "else"):
            outer, taken = stack[-1]
            v = True if word == "else" else pp_eval(expr, defined)
            live = outer and not taken and v is not False
            stack[-1][1] = taken or v is True
        elif stack:
            live = stack.pop()[0]
    if live:
        spans.append((at, len(code)))
    return spans


def only_live(text, spans):
    out, at = [], 0
    for a, b in spans:
        out.append(_spaces(text[at:a]))
        out.append(text[a:b])
        at = b
    out.append(_spaces(text[at:]))
    return "".join(out)


def block_after(code, pos):
    """(start, end) of the first {...} after `pos`."""
    start = code.find("{", pos)
    return (start, match_brace(code, start)) if start >= 0 else None


class Registry:
    """engine/include/strata/artifact/model_family.hpp."""

    def __init__(self, tree, out):
        text, code = without_comments(tree.text(FAMILY_HEADER)), tree.code(FAMILY_HEADER)

        def body(pattern):
            m = re.search(pattern, code)
            span = block_after(code, m.end() - 1) if m else None
            return text[span[0]:span[1]] if span else ""

        def enum(name):
            return [n for n in re.findall(r"\b([A-Za-z_]\w*)\s*(?:=\s*\w+\s*)?(?=[,}])", body(r"\benum\s+class\s+%s\b[^{;]*" % name))]
        self.families = [f for f in enum("ModelFamily") if f != "Unknown"]
        self.variants = [v for v in enum("ModelVariant") if v != "Default"]
        from_arch = body(r"\bmodel_family_from_arch\s*\([^)]*\)\s*")
        self.arch_of = {f: a for a, f in re.findall(r'==\s*"([^"]+)"\s*\)\s*return\s+(?:\w+::)*ModelFamily::(\w+)', from_arch)}
        self.runs = re.findall(r"ModelFamily::(\w+)", body(r"\bmodel_family_runs\s*\([^)]*\)\s*"))
        names = dict(self._cases(body(r"\bmodel_family_arch\s*\([^)]*\)\s*"), "ModelFamily"))
        titles = dict(self._cases(body(r"\bmodel_family_title\s*\([^)]*\)\s*"), "ModelFamily"))
        if not self.families:
            out.append(Violation("registry", FAMILY_HEADER, "no `enum class ModelFamily`"))
        for f in self.families:
            if f not in self.arch_of:
                out.append(Violation("registry", FAMILY_HEADER, "ModelFamily::%s has no architecture in model_family_from_arch" % f))
            elif names.get(f) != self.arch_of[f]:
                out.append(Violation("registry", FAMILY_HEADER, "model_family_arch(ModelFamily::%s) is %s, model_family_from_arch says "
                                     "\"%s\"" % (f, '"%s"' % names[f] if f in names else "missing", self.arch_of[f])))
            if f not in titles:
                out.append(Violation("registry", FAMILY_HEADER, "ModelFamily::%s has no title in model_family_title" % f))
        for f in sorted(set(self.arch_of) - set(self.families)):
            out.append(Violation("registry", FAMILY_HEADER, "model_family_from_arch returns ModelFamily::%s, which the enum does not have" % f))
        for helper in ("model_variant_name", "model_variant_title"):
            have = dict(self._cases(body(r"\b%s\s*\([^)]*\)\s*" % helper), "ModelVariant"))
            for v in self.variants:
                if v not in have:
                    out.append(Violation("registry", FAMILY_HEADER, "ModelVariant::%s is missing from %s" % (v, helper)))
        for v in self.variants:
            if self.family_of_variant(v) is None:
                out.append(Violation("registry", FAMILY_HEADER, "ModelVariant::%s does not start with a ModelFamily's name" % v))

    @staticmethod
    def _cases(body, enum):
        for m in re.finditer(r"((?:case\s+(?:\w+::)*%s::\w+\s*:\s*)+)return\s+\"([^\"]*)\"" % enum, body):
            for f in re.findall(r"%s::(\w+)" % enum, m.group(1)):
                yield f, m.group(2)

    def family_of_variant(self, variant):
        hits = [f for f in self.families if variant.startswith(f)]
        return max(hits, key=len) if hits else None


def dispatches(code, spans, registry):
    """(namespace, ModelFamily) of every `strata::<namespace>::run(` in the switch: the family is that of the last
    ModelFamily / ModelVariant enumerator named before the call."""
    out = {}
    for start, end in spans:
        for m in re.compile(r"\b(\w+)::run\s*\(").finditer(code, start, end):
            fam = None
            for e in re.compile(r"\bModel(Family|Variant)::(\w+)").finditer(code, start, m.start()):
                kind, name = e.group(1), e.group(2)
                if kind == "Family" and name != "Unknown":
                    fam = name
                elif kind == "Variant" and registry.family_of_variant(name):
                    fam = registry.family_of_variant(name)
            out[m.start()] = (m.group(1), fam)
    return [out[k] for k in sorted(out)]


def check_registry(tree):
    out = []
    exes, macros = family_executables(tree, out)
    for rel in (FAMILY_HEADER, GENERATE):
        if not tree.exists(rel):
            out.append(Violation("registry", rel, "not found"))
    if not (tree.exists(FAMILY_HEADER) and tree.exists(GENERATE)):
        return out, exes
    registry = Registry(tree, out)
    raw, code = tree.text(GENERATE), tree.code(GENERATE)
    text = without_comments(raw)
    switch = [b for b in (block_after(code, m.end()) for m in re.finditer(SWITCH_MARK, raw)) if b]
    flag = re.search(r'"--families"', text)
    listing = block_after(code, flag.end()) if flag else None
    if not switch:
        out.append(Violation("registry", GENERATE, "no block marked `%s`" % SWITCH_MARK))
    if listing is None:
        out.append(Violation("registry", GENERATE, "no `--families` block"))
    if not switch or listing is None:
        return out, exes

    def view(defined):
        spans = live_spans(code, defined)
        live_code, live_text = only_live(code, spans), only_live(text, spans)
        listed = {w for s in re.findall(r'"((?:[^"\\]|\\.)*)"', live_text[listing[0]:listing[1]])
                  for w in re.sub(r"\\[nrt]", " ", s).split() if "%" not in w}
        return dispatches(live_code, switch, registry), listed

    every = dispatches(code, switch, registry)
    base = {registry.arch_of[f] for f in registry.runs if f in registry.arch_of}
    full, listed = view(macros)
    reached = {}
    for ns, fam in full:
        reached.setdefault(ns, set()).add(fam)
    for ns, fam in full:
        if fam is None:
            out.append(Violation("registry", GENERATE, "the dispatch to %s::run names no ModelFamily / ModelVariant" % ns))
        elif fam not in registry.arch_of:
            out.append(Violation("registry", GENERATE, "the dispatch to %s::run is on ModelFamily::%s, which %s does not register"
                                 % (ns, fam, FAMILY_HEADER)))

    for exe in sorted(exes.values(), key=lambda e: e.name):
        ns = exe.family
        if exe.main:
            m = re.search(r"\b(\w+)::run\s*\(", tree.code(exe.main))
            ns = m.group(1) if m else ns
        if ns in reached:
            for fam in sorted(f for f in reached[ns] if f in registry.arch_of):
                if registry.arch_of[fam] not in listed:
                    out.append(Violation("registry", exe.name, "`strata --families` does not list \"%s\" (engine/src/%s)"
                                         % (registry.arch_of[fam], exe.family), exe.name))
        elif any(n == ns for n, _f in every):
            out.append(Violation("registry", exe.name, "the dispatch to %s::run in %s is compiled out: its macro is not among strata's "
                                 "target_compile_definitions (%s)" % (ns, GENERATE, ", ".join(sorted(macros)) or "none"), exe.name))
        else:
            out.append(Violation("registry", exe.name, "engine/src/%s has an executable, but %s in %s does not dispatch to %s::run, "
                                 "and so `strata --families` does not offer its architecture" % (exe.family, SWITCH_MARK, GENERATE, ns), exe.name))

    # --families against the switch, with every family built, none, only one, and all but one
    configs = [macros, set()] + [{m} for m in sorted(macros)] + [macros - {m} for m in sorted(macros)]
    told = set()
    for cfg in configs:
        got, says = view(cfg)
        want = base | {registry.arch_of[f] for _n, f in got if f in registry.arch_of}
        if says != want and (frozenset(says), frozenset(want)) not in told:
            told.add((frozenset(says), frozenset(want)))
            out.append(Violation("registry", GENERATE, "built with %s, `strata --families` lists {%s} and the family switch runs {%s}" % (
                ", ".join(sorted(cfg)) or "no STRATA_HAVE_*", " ".join(sorted(says)), " ".join(sorted(want)))))
    return out, exes


# ------------------------------------------------------------------------------------------------------------- main

def run(root, allowlist=()):
    """(violations, allowed violations, summary) of a checkout."""
    tree = Tree(root)
    allow = set(allowlist)
    if not os.path.isdir(tree.path("engine/src")):
        return [Violation("registry", "engine/src", "not found")], [], ""
    inc = check_includes(tree)
    ker, kernels = check_kernels(tree)
    reg, exes = check_registry(tree)
    bad, allowed = inc + ker, []
    for v in reg:
        (allowed if v.name and v.name in allow else bad).append(v)
    for name in sorted(allow & set(exes) - {v.name for v in reg}):
        bad.append(Violation("registry", name, "is dispatched now: remove it from LEGACY_DISPATCH_ALLOWLIST"))
    dirs = [d for d in tree.subdirs("engine/src") if d in tree.families()]
    summary = "%d family directories (%s), %d __global__ kernels, %d family executables (%s)" % (
        len(dirs), ", ".join(dirs), kernels, len(exes), ", ".join(sorted(exes)))
    return bad, allowed, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=ROOT, help="the checkout to check (default: this one)")
    ap.add_argument("--no-allowlist", action="store_true", help="do not apply LEGACY_DISPATCH_ALLOWLIST")
    args = ap.parse_args(argv)
    bad, allowed, summary = run(args.root, () if args.no_allowlist else LEGACY_DISPATCH_ALLOWLIST)
    for v in allowed:
        print("allowed (legacy) %s" % v)
    for v in bad:
        print("FAIL %s" % v)
    if summary:
        print("model boundaries: %s" % summary)
    print("model boundaries: %s%s" % ("%d violation(s), see docs/MODEL_ADDITION_RULES.md" % len(bad) if bad else "ok",
                                      ", %d allowed (LEGACY_DISPATCH_ALLOWLIST)" % len(allowed) if allowed else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
