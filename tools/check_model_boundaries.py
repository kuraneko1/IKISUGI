#!/usr/bin/env python3
"""Model boundary check: the mechanical part of docs/MODEL_ADDITION_RULES.md.  Python 3.8+, standard library only, no build.

    python tools/check_model_boundaries.py                  exit 1 on a violation that LEGACY_DISPATCH_ALLOWLIST does not cover
    python tools/check_model_boundaries.py --no-allowlist   exit 1 on any violation: the allowlist is not applied
    python tools/check_model_boundaries.py --root DIR       check another checkout

  1  includes   a model family's directory (engine/src/<family>/, engine/include/strata/<family>/) never includes a file of
                another family's.  Code the families share (engine/src/<trunk>_common/, engine/src/adapters/, SHARED_DIRS, a file
                directly under engine/src/ or engine/include/) never includes a family's; engine/src/adapters/ includes only
                ADAPTER_TARGETS, *_common and engine/include/.  engine/src/program/ is the dispatcher: it may include a family's
                public header, and nothing outside it includes it.  Every #include is followed, whatever the file's extension.
  2  kernels    device code (a __global__ or __device__ function, or one behind a macro that expands to either) names no model
                identity in its template list, parameters, body or the #if lines of its file; a *_kernels.cuh names none at
                all.  See `identity` for what counts as a name.
  3  registry   every standalone family executable (strata-<family>) is dispatched by THE FAMILY SWITCH in
                engine/src/program/generate.cpp, with `==` or `case`, on the ModelFamily / ModelVariant FAMILY_MODELS gives its
                directory; every ModelVariant of a dispatched family is dispatched, and only on classify_model's answer; no family
                is run or named by `using` anywhere else in that file; model_family.hpp's tables agree; `strata --families` lists
                exactly what the switch dispatches for every combination of STRATA_HAVE_* macros; and no error of classify_model /
                model_variant is dropped (an empty catch, an unused answer).
  4  flags      engine/src/*_common/ and engine/src/adapters/ (and the same under engine/include/strata/) have no is_mla / is_dense /
                is_qsa in any file, comments included; the directories in FLAG_LINES have at most that many lines with is_mla.

Checks 1, 2 and 4 have no allowlist.  LEGACY_DISPATCH_ALLOWLIST covers one violation of check 3, "no dispatch at all", for the
executables it names; an entry that is dispatched, or names no family executable, is itself a violation.  It is empty.

Not checked here, reviewed instead: model branches in host code (`if (is_mla)` in an engine's layer loops, KV allocation, prefill or
decode) beyond check 4's count, an identity under a neutral name (`mode == 2`), code copied between families, what CMake links,
classification done outside gguf_reader.hpp, that an engine calls the guard before it allocates, branches in existing hot paths,
parity, spill and speed.

Text is read with comments and string literals blanked; all #if branches are read in checks 1 and 2.  Exit 0 = clean, 1 = a violation.
"""
import argparse
import itertools
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Standalone family executables that existed before the rules and are not wired into THE FAMILY SWITCH.  Every one of them is wired
# now: the list is empty, and stays empty (docs/MODEL_ADDITION_RULES.md, rule 6; the test holds it).
LEGACY_DISPATCH_ALLOWLIST = frozenset()

# The lines with is_mla (as `grep -rc` counts them, every file of the directory together) that a family may still have: the transitional
# Qwen35QsaMla support of qsa27b, 23 lines when the rules came (commit b29c565).  The numbers only shrink.
FLAG_LINES = {"qsa27b": 13}
_FLAG = re.compile(r"is_(?:mla|dense|qsa)", re.I)
_MLA_FLAG = re.compile(r"is_mla", re.I)

# what each family's engine runs: its directory (= its namespace) -> the ModelFamily, and the ModelVariants when that has some.
# The switch may dispatch a family to nothing else; a new family adds its line here.
FAMILY_MODELS = {
    "qwen35": ("Qwen35Moe", ()),          # the directory's name predates the GGUF architecture `qwen35` (Qwen3.8-27B)
    "inkling2": ("Inkling2", ()),
    "gigachat4": ("GigaChat4", ()),
    "qwen27b_dense": ("Qwen35", ("Qwen35Dense",)),
    "qsa27b": ("Qwen35", ("Qwen35Qsa", "Qwen35QsaMla")),   # QsaMla until qsa27b_mla exists (rule 3, scope of stage 2)
    "qsa27b_mla": ("Qwen35", ("Qwen35QsaMla",)),
}

# engine/src/<dir> that is nobody's family.  Any other directory is a family unless its name ends in _common.
SHARED_DIRS = {"artifact", "core", "quant", "prefill", "kernels", "plan", "program", "spec", "ngram", "platform", "image",
               "split", "hip_compat", "adapters"}
COMMON_SUFFIX = "_common"
ADAPTERS = "adapters"                              # optional features shared by several families (class C)
ADAPTER_TARGETS = {"adapters", "core", "kernels"}  # the engine/src/<dir> they may include, with *_common
DISPATCHER = "engine/src/program/"

# strata* executables that are not a model family's engine
NON_FAMILY_EXECUTABLES = {"strata", "strata-device", "strata-load", "strata-concurrent", "strata-overlap", "strata-q36ref",
                          "strata-gguf", "strata-dequant", "strata-plan"}

# names of a model's identity.  The exact ones the rules list:
FORBIDDEN_IDENTITY = {
    "is_dense", "is_qsa", "is_mla", "has_qsa", "has_mla", "use_qsa", "use_mla", "use_dense",
    "ModelFamily", "ModelVariant", "model_family", "model_variant", "is_qwen35", "is_gigachat",
    "IS_DENSE", "IS_QSA", "IS_MLA", "HAS_QSA", "HAS_MLA", "USE_QSA", "USE_MLA", "USE_DENSE",
}
# and, with camelCase split and case folded: the same stems anywhere in a name (is_mla_layer, kUseMla, STRATA_IS_MLA)
_STEM = re.compile(r"(?:^|_)(?:is|has|use)_?(?:dense|qsa|mla|qwen|gigachat|inkling)")
# words that can only mean the model in device code.  `variant` alone is not one: it also names a kernel's own variants (the bench
# switch of attn_part_kernel in engine/src/kernels/cuda/dflash2.cu); a `variant` that means the model is for the review.
_WORDS = {"family", "arch", "model_family", "model_variant", "model_arch", "model_kind", "model_type", "model_id"}
_BARE = re.compile(r"(?:k_?)?(?:dense|qsa|mla)$")            # `bool mla`, `<bool DENSE>`, `if (kMla)`: a flag, not a layout
_BARE_MACRO = re.compile(r"(?:strata_)?(?:dense|qsa|mla)$")  # #if MLA, #ifdef STRATA_QSA
_FLAG_TYPE = re.compile(r"\b(?:bool|int|unsigned|short|char|auto|u?int(?:8|16|32|64)_t|size_t)\s+(?:const\s+)?(\w+)")
_FLAG_CONDITION = re.compile(r"\b(?:if\s*(?:constexpr\s*)?|while\s*)(?=\()")
_FLAG_OPERAND = re.compile(r"(?<![\w.>:])(\w+)\s*(?=[)&|=!?])")
_FLAG_TERNARY = re.compile(r"(?<![\w.>:])(\w+)\s*\?")

NOT_SOURCE = (".bin", ".txt", ".md", ".json", ".py", ".png", ".csv")
CMAKE_MAIN = "engine/cmake/strata_gpu_engine.cmake"
GENERATE = "engine/src/program/generate.cpp"
FAMILY_HEADER = "engine/include/strata/artifact/model_family.hpp"
SWITCH_MARK = "THE FAMILY SWITCH"
IDENT = re.compile(r"\b[A-Za-z_]\w*")
DEVICE = re.compile(r"\b__(?:global|device)__\b")


class Violation:
    def __init__(self, check, where, what, name="", legacy=False):
        self.check, self.where, self.what = check, where, what
        self.name, self.legacy = name, legacy   # check 3: the executable, and whether the allowlist may cover this

    def __str__(self):
        return "[%s] %s: %s" % (self.check, self.where, self.what)


# ------------------------------------------------------------------------------------------------------------- text

_LEX = re.compile(
    r"""(?P<comment>//(?:\\\r?\n|[^\n])*|/\*.*?(?:\*/|\Z))"""
    r"""|(?P<raw>\b(?:u8|u|U|L)?R"(?P<delim>[^()\\\s]{0,16})\(.*?\)(?P=delim)")"""
    r"""|(?P<string>"(?:[^"\\\n]|\\(?:\r?\n|.))*"?)"""
    r"""|(?P<char>(?<![0-9A-Za-z_])(?:u8|u|U|L)?'(?:[^'\\\n]|\\.)*'?)""", re.S)
# a preprocessor line with its continuations
_DIRECTIVE = re.compile(r"^[ \t]*#[ \t]*([A-Za-z_]\w*)((?:[^\n\\]|\\(?:\r?\n|[^\n]))*)", re.M)
_CONDITION = ("if", "ifdef", "ifndef", "elif", "elifdef", "elifndef")


def _spaces(s):
    return re.sub(r"[^\n]", " ", s)


def without_comments(text):
    """The text with its comments blanked: same length, same lines."""
    return _LEX.sub(lambda m: _spaces(m.group()) if m.group("comment") is not None else m.group(), text)


def code_only(text):
    """The text with comments and the insides of string and character literals blanked: same length, same lines."""
    def blank(m):
        s = m.group()
        if m.group("comment") is not None:
            return _spaces(s)
        return s if len(s) < 3 else s[0] + _spaces(s[1:-1]) + s[-1]
    return _LEX.sub(blank, text)


def without_directives(code):
    return _DIRECTIVE.sub(lambda m: _spaces(m.group()), code)


def line_of(text, pos):
    return text.count("\n", 0, pos) + 1


def match_brace(code, start):
    """The position after the bracket that closes the one at `start`; the end of the text when none does."""
    o, c = code[start], {"{": "}", "(": ")"}[code[start]]
    depth = 0
    for m in re.compile("[%s%s]" % (re.escape(o), re.escape(c))).finditer(code, start):
        depth += 1 if m.group() == o else -1
        if depth == 0:
            return m.end()
    return len(code)


_BODY = re.compile(r"[{}]|" + _DIRECTIVE.pattern, re.M)


def match_body(code, start):
    """The end of the function body whose `{` is at `start`.  Braces are counted along the #if branches: every branch starts
    from the depth its #if had, and a body that closes inside a conditional ends with it (each branch may close it)."""
    depth, stack, closed, pos = 0, [], None, start
    while True:
        m = _BODY.search(code, pos)
        if m is None:
            return closed or len(code)
        pos = m.end()
        if m.group() == "{":
            depth += 1
        elif m.group() == "}":
            depth -= 1
            if depth <= 0:
                if not stack:
                    return m.end()
                closed = m.end()
        elif m.group(1) in ("if", "ifdef", "ifndef"):
            stack.append(depth)
        elif m.group(1) in ("elif", "else", "elifdef", "elifndef"):
            if stack:
                depth = stack[-1]
            else:            # the body started inside a branch: the other branches are not its text
                nest = 1
                while nest:
                    d = _DIRECTIVE.search(code, pos)
                    if d is None:
                        return len(code)
                    pos = d.end()
                    nest += {"if": 1, "ifdef": 1, "ifndef": 1, "endif": -1}.get(d.group(1), 0)
        elif m.group(1) == "endif" and stack:
            stack.pop()
            if closed and not stack:
                return m.end()


class Tree:
    """The files of a checkout, read once."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.real = os.path.realpath(self.root)
        self._text, self._code, self._files = {}, {}, {}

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

    def files(self, top):
        if top not in self._files:
            out = []
            for base, dirs, files in os.walk(self.path(top)):
                dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith((".", "build")))
                out += [os.path.relpath(os.path.join(base, n), self.root).replace(os.sep, "/") for n in sorted(files)]
            self._files[top] = [f for f in out if not f.endswith(NOT_SOURCE)]
        return self._files[top]

    def sources(self):
        """Every source file of engine/src and engine/include, whatever its extension."""
        return self.files("engine/src") + self.files("engine/include")

    def subdirs(self, top):
        p = self.path(top)
        return sorted(d for d in os.listdir(p) if os.path.isdir(os.path.join(p, d))) if os.path.isdir(p) else []

    def families(self):
        """The family directories of engine/src: every directory that is neither shared nor a <trunk>_common (a directory
        nobody classified is a family, so it cannot become shared code by accident)."""
        found = {d for d in self.subdirs("engine/src") if d not in SHARED_DIRS and not d.endswith(COMMON_SUFFIX)
                 and not d.startswith(".")}
        return found | set(FAMILY_MODELS)


# ------------------------------------------------------------------------------------------------- 1: family includes

INCLUDE = re.compile(r"^[ \t]*#[ \t]*include(?:_next)?\b(?:[ \t]|\\\r?\n)*", re.M)
INCLUDE_ROOTS = ("engine/include", "engine/src", "engine", "")


def owner(rel, families):
    """Whose file this is: ("family" | "common" | "adapters" | "shared", name)."""
    parts = rel.split("/")
    if parts[:2] == ["engine", "src"] and len(parts) > 3:
        d = parts[2]
    elif parts[:3] == ["engine", "include", "strata"] and len(parts) > 4:
        d = parts[3]
    else:
        return ("shared", "/".join(parts[:-1]) or ".")   # loose files belong to nobody's family: everybody may include them
    if d.endswith(COMMON_SUFFIX):
        return ("common", d)
    if d in families:
        return ("family", d)
    return ("adapters", d) if d == ADAPTERS else ("shared", d)


def in_tree(rel):
    return rel.startswith(("engine/src/", "engine/include/"))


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
    if os.path.isabs(target) or not in_tree(rel):
        return None
    mine = owner(rel, families)
    for fam in sorted(families, key=lambda f: (mine != ("family", f), f)):   # through an -I of a family's directory, its own first
        for b in ("engine/src/%s/%s" % (fam, target), "engine/include/strata/%s/%s" % (fam, target)):
            if tree.exists(b):
                return b
    for b in bases:   # not there (generated, or a typo): judged by the path it spells
        if in_tree(b) and (owner(b, families)[0] in ("family", "common", "adapters") or b.startswith(DISPATCHER)):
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


def include_problem(rel, own, dest, families):
    """Why `rel` (owned by `own`) must not include `dest`, or ""."""
    kind, name = own
    theirs = owner(dest, families)
    if theirs[0] == "family" and theirs != own:
        if kind == "family":
            return "family '%s' includes family '%s' (%s)" % (name, theirs[1], dest)
        if kind == "common":
            return "shared trunk '%s' includes family '%s' (%s)" % (name, theirs[1], dest)
        if not (rel.startswith(DISPATCHER) and dest.startswith("engine/include/strata/")):
            return "shared code ('%s') includes family '%s' (%s)" % (name, theirs[1], dest)
    if dest.startswith(DISPATCHER) and not rel.startswith(DISPATCHER):
        return "includes the dispatcher (%s): it knows every family" % dest
    if kind == "adapters" and theirs[0] != "common" and not dest.startswith("engine/include/") and \
            not any(dest.startswith("engine/src/%s/" % d) for d in ADAPTER_TARGETS):
        return "an adapter includes %s: adapters use engine/src/{%s}, *%s and engine/include only" % (
            dest, ",".join(sorted(ADAPTER_TARGETS)), COMMON_SUFFIX)
    return ""


def check_includes(tree):
    """The violations, and the files outside engine/src and engine/include that an #include reached."""
    out, families = [], tree.families()
    todo, seen = list(tree.sources()), set()
    while todo:
        rel = todo.pop(0)
        if rel in seen:
            continue
        seen.add(rel)
        own = owner(rel, families)
        for line, target, quoted in includes_of(tree, rel):
            where = "%s:%d" % (rel, line)
            if target is None:
                if own[0] != "shared":
                    out.append(Violation("includes", where, "a computed #include cannot be checked; name the file"))
                continue
            dest = resolve_include(tree, rel, target, quoted, families)
            if dest is None or dest.startswith("engine/third_party/"):
                continue
            problem = include_problem(rel, own, dest, families)
            if problem:
                out.append(Violation("includes", where, problem))
            if dest not in seen and tree.exists(dest):
                todo.append(dest)
    return out, sorted(f for f in seen if not in_tree(f))


# --------------------------------------------------------------------------------------------------- 2: kernel purity

def snake(ident):
    """camelCase and PascalCase split, case folded: kUseMla -> k_use_mla, IsMLALayer -> is_mla_layer."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", ident)
    return re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", s).lower()


def identity(ident):
    """Whether a name is a model's identity wherever it stands in device code."""
    s = snake(ident)
    return ident in FORBIDDEN_IDENTITY or s in _WORDS or _STEM.search(s) is not None


def identities(code, start, end):
    """The (position, name) of every model identity in a piece of device code."""
    found = {m.start(): m.group() for m in IDENT.finditer(code, start, end) if identity(m.group())}
    # the bare words (mla, dense, qsa) name layouts too, so only where they are flags: declared as one, or tested
    flags = list(_FLAG_TYPE.finditer(code, start, end)) + list(_FLAG_TERNARY.finditer(code, start, end))
    for m in _FLAG_CONDITION.finditer(code, start, end):
        flags += _FLAG_OPERAND.finditer(code, m.end(), min(end, match_brace(code, m.end())))
    found.update({m.start(1): m.group(1) for m in flags if _BARE.match(snake(m.group(1)))})
    for m in _DIRECTIVE.finditer(code, start, end):
        found.update(condition_identities(m))
    return sorted(found.items())


def condition_identities(directive):
    if directive.group(1) not in _CONDITION:
        return {}
    return {directive.start(2) + m.start(): m.group() for m in IDENT.finditer(directive.group(2))
            if identity(m.group()) or _BARE_MACRO.match(snake(m.group()))}


def declaration_end(plain, pos):
    """Where the declaration that goes on at `pos` ends: its `{` or `;` outside parentheses."""
    depth = 0
    for m in re.compile(r"[(){};]").finditer(plain, pos):
        c = m.group()
        if c == "(":
            depth += 1
        elif c == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            return m.start()
    return len(plain)


def template_end(plain, pos):
    """The position after the `>` that closes the template parameter list whose `<` is at `pos`."""
    angle = paren = 0
    for m in re.compile(r"[<>(){};]|->").finditer(plain, pos):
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
    return len(plain)


def qualifier_macros(tree, rels):
    """The macros that expand to __global__ / __device__ (STRATA_HD): (those that qualify what follows, those that are a whole
    definition of their own, with a `{`)."""
    bodies = {}
    for rel in rels:
        for m in _DIRECTIVE.finditer(tree.code(rel)):
            n = re.match(r"\s*([A-Za-z_]\w*)(\()?", m.group(2)) if m.group(1) == "define" else None
            if n:
                bodies.setdefault(n.group(1), []).append(m.group(2)[n.end(1):])
    device = set()
    while True:
        more = {n for n, bs in bodies.items() if n not in device
                and any(DEVICE.search(b) or any(i.group() in device for i in IDENT.finditer(b)) for b in bs)}
        if not more:
            break
        device |= more
    whole = {n for n in device if any("{" in b for b in bodies[n])}
    return device - whole, whole


def kernel_regions(code, plain, qualifies, whole):
    """(what, start, end) of every piece of device code: template lists, signatures, bodies, macros that hold some."""
    q = re.compile(r"\b(?:%s)\b" % "|".join(["__global__", "__device__"] + sorted(qualifies)))
    for m in re.compile(r"\btemplate\s*<").finditer(plain):
        end = template_end(plain, m.end() - 1)
        if q.search(plain, end, declaration_end(plain, end)):
            yield "template parameter", m.start(), end
    done = 0
    for m in q.finditer(plain):
        if m.start() < done:   # __host__ __device__, or inside what was already read
            continue
        end = declaration_end(plain, m.end())
        yield "parameter", m.start(), end
        done = end
        if end < len(plain) and plain[end] == "{":
            done = match_body(code, end)
            yield "body", end, done
    if whole:
        for m in re.compile(r"\b(?:%s)\s*(?=\()" % "|".join(sorted(whole))).finditer(plain):
            yield "macro argument", m.start(), match_brace(plain, m.end())
    for m in _DIRECTIVE.finditer(code):
        if m.group(1) == "define" and (q.search(m.group(2)) or DEVICE.search(m.group(2))):
            yield "macro", m.start(2), m.end()


def check_kernels(tree, extra=()):
    out, count = [], 0
    rels = tree.sources() + list(extra)
    qualifies, whole = qualifier_macros(tree, dict.fromkeys(rels + tree.files("engine/bench") + tree.files("engine/tests")))
    names = re.compile(r"\b(?:%s)\b" % "|".join(["__global__", "__device__"] + sorted(qualifies | whole)))
    for rel in rels:
        code = tree.code(rel)
        seen = set()

        def tell(what, hits):
            for pos, name in hits:
                if pos not in seen:
                    seen.add(pos)
                    out.append(Violation("kernels", "%s:%d" % (rel, line_of(code, pos)),
                                         "%s names a model identity: %s" % (what, name)))
        if names.search(code):
            count += len(re.findall(r"\b__global__\b", code))
            regions = list(kernel_regions(code, without_directives(code), qualifies, whole))
            for what, start, end in regions:
                tell("a device function's %s" % what if what in ("parameter", "template parameter", "body") else what, identities(code, start, end))
            if regions:
                for m in _DIRECTIVE.finditer(code):
                    tell("an #%s of a file with device code" % m.group(1), sorted(condition_identities(m).items()))
        if rel.endswith("_kernels.cuh"):
            tell("a kernel header", identities(code, 0, len(code)))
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


class CMake:
    """The family executables, and the STRATA_HAVE_* macros `strata` is compiled with: its own, and the PUBLIC / INTERFACE ones
    of what it links (through the PUBLIC / INTERFACE links of that)."""

    def __init__(self, tree, out):
        families = tree.families()
        rels = [CMAKE_MAIN, "engine/CMakeLists.txt"] + [f for f in self._cmake_files(tree)]
        self.exes = {}
        own, usage, links, forward = set(), {}, set(), {}
        for rel in dict.fromkeys(rels):
            if not tree.exists(rel):
                if rel == CMAKE_MAIN:
                    out.append(Violation("registry", rel, "not found"))
                continue
            for cmd, args in cmake_commands(tree.text(rel)):
                if cmd in ("target_compile_definitions", "target_link_libraries") and args:
                    scope = "PUBLIC"   # target_link_libraries without a keyword propagates
                    for a in args[1:]:
                        if a in ("PUBLIC", "PRIVATE", "INTERFACE"):
                            scope = a
                        elif cmd == "target_compile_definitions" and a.startswith("STRATA_HAVE_"):
                            if args[0] == "strata" and scope != "INTERFACE":
                                own.add(a.split("=")[0])
                            if scope != "PRIVATE":
                                usage.setdefault(args[0], set()).add(a.split("=")[0])
                        elif cmd == "target_link_libraries":
                            if args[0] == "strata":
                                links.add(a)
                            elif scope != "PRIVATE":
                                forward.setdefault(args[0], set()).add(a)
                elif cmd == "add_executable" and args and args[0] not in NON_FAMILY_EXECUTABLES:
                    self._executable(tree, families, rel, args, out)
        self.macros, reached = set(own), set()
        todo = list(links)
        while todo:
            lib = todo.pop()
            if lib not in reached:
                reached.add(lib)
                self.macros |= usage.get(lib, set())
                todo += forward.get(lib, ())

    @staticmethod
    def _cmake_files(tree):
        for base, dirs, names in os.walk(tree.path("engine/cmake")):
            dirs.sort()
            for n in sorted(names):
                if n.endswith(".cmake"):
                    yield os.path.relpath(os.path.join(base, n), tree.root).replace(os.sep, "/")

    def _executable(self, tree, families, rel, args, out):
        src = [(m.group(1), m.group(0)) for a in args[1:] for m in [re.search(r"\bsrc/(\w+)/(?:[\w.-]+/)*[\w.-]+$", a)]
               if m and m.group(1) in families]
        main = [x for x in src if re.search(r"_main\.\w+$", x[1])]
        if main or (args[0].startswith("strata-") and src):
            fam, path = (main or src)[0]
            self.exes[args[0]] = Executable(args[0], fam, "engine/" + path if tree.exists("engine/" + path) else "")
            if fam not in FAMILY_MODELS:
                out.append(Violation("registry", args[0], "engine/src/%s is not in FAMILY_MODELS: say which ModelFamily / ModelVariant "
                                     "it runs" % fam, args[0]))
        elif args[0].startswith("strata-"):
            out.append(Violation("registry", rel, "executable %s is neither a known helper (NON_FAMILY_EXECUTABLES) nor built "
                                 "from a family directory" % args[0], args[0]))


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


def only_live(text, code, defined):
    """`text` with what cannot be compiled with exactly the STRATA_HAVE_* macros in `defined` blanked, directives too (`code` is
    the same text with comments and strings blanked)."""
    out, stack, at, live = [], [], 0, True
    for m in _DIRECTIVE.finditer(code):
        out.append(text[at:m.start()] if live else _spaces(text[at:m.start()]))
        out.append(_spaces(text[m.start():m.end()]))
        at = m.end()
        word, expr = m.group(1), re.sub(r"\\\r?\n", " ", m.group(2))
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
        elif stack and word == "endif":
            live = stack.pop()[0]
    out.append(text[at:] if live else _spaces(text[at:]))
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

    def variants_of(self, family):
        return [v for v in self.variants if self.family_of_variant(v) == family]


_ENUMERATOR = r"(?:\w+::)*Model(Family|Variant)::(\w+)"
_COMPARE = re.compile(r"(==|!=)\s*" + _ENUMERATOR + r"|" + _ENUMERATOR + r"\s*(==|!=)")
_CASE = re.compile(r"\bcase\s+" + _ENUMERATOR + r"\s*:")


class Dispatch:
    """One `strata::<namespace>::run(` of the switch, with the enumerators the conditions around it compare."""

    def __init__(self, namespace):
        self.namespace, self.families, self.variants, self.problems = namespace, set(), set(), []


def dispatches(code, spans):
    """Every dispatch in the switch.  Its conditions: the statement the call stands in, and the headers of the blocks around it."""
    out = {}
    for start, end in spans:
        for m in re.compile(r"\b(\w+)::run\s*\(").finditer(code, start, end):
            d = Dispatch(m.group(1))
            opens, stack = [], []
            for b in re.compile(r"[{}]").finditer(code, start, m.start()):
                stack.append(b.start()) if b.group() == "{" else (stack.pop() if stack else None)
            opens = stack[1:]   # the first is the switch block itself
            for at in opens + [m.start()]:
                head = re.compile(r"[;{}]")
                last = max([x.end() for x in head.finditer(code, start, at)] + [start])
                context = code[last:at]
                for c in _COMPARE.finditer(context):
                    op, kind, name = (c.group(1), c.group(2), c.group(3)) if c.group(1) else (c.group(6), c.group(4), c.group(5))
                    if op == "!=":
                        if name != "Unknown":
                            d.problems.append("`!= Model%s::%s`" % (kind, name))
                    elif name not in ("Unknown", "Default"):
                        (d.families if kind == "Family" else d.variants).add(name)
                for c in _CASE.finditer(context):
                    if c.group(2) not in ("Unknown", "Default"):
                        (d.families if c.group(1) == "Family" else d.variants).add(c.group(2))
                if re.search(r"!\s*\((?=[^()]*Model(?:Family|Variant)::)", context):
                    d.problems.append("a negated condition")
                if re.search(r"\belse\b(?!\s*if)", context):
                    d.problems.append("a bare `else`")
                if re.search(r"\bdefault\s*:", context):
                    d.problems.append("`default:`")
            out[m.start()] = d
    return [out[k] for k in sorted(out)]


def swallowed(code):
    """(position, why) for every way generate.cpp drops an answer of classify_model / model_variant."""
    call = re.compile(r"\b(?:classify_model|model_variant|classify_model_variant)\s*\(")
    for m in re.compile(r"\btry\s*(?=\{)").finditer(code):
        end = match_brace(code, m.end())
        if not call.search(code, m.end(), end):
            continue
        pos = end
        while True:
            c = re.compile(r"\s*catch\s*(?=\()").match(code, pos)
            if not c:
                break
            brace = block_after(code, match_brace(code, c.end()))
            if brace is None:
                break
            handler = code[brace[0] + 1:brace[1] - 1]
            if not re.search(r"\breturn\s+(?:[1-9]\d*|EXIT_FAILURE)\s*;|\bthrow\b|\b(?:_?exit|quick_exit|abort)\s*\(", handler):
                yield c.start(), "a catch that does not return an error drops what the model check threw (%s)" % (
                    "empty" if not handler.strip() else "no error return")
            pos = brace[1]
    for m in call.finditer(code):
        before = code[max(0, m.start() - 200):m.start()].rstrip()
        before = re.sub(r"(?:\w+\s*::\s*)+$", "", before).rstrip()
        if re.search(r"(?:[;{}]|\(\s*void\s*\))$", before):
            yield m.start(), "the answer of %s is not used" % m.group().rstrip("( \t\n")


def check_outside(code, spans, families):
    """Family engines that are run, or named by `using`, outside THE FAMILY SWITCH: (position, why)."""
    inside = lambda pos: any(a <= pos < b for a, b in spans)
    for m in re.compile(r"\b(\w+)\s*::\s*run\b").finditer(code):
        if m.group(1) in families and not inside(m.start()):
            yield m.start(), "%s::run outside %s: the switch is the only place that picks an engine" % (m.group(1), SWITCH_MARK)
    for m in re.compile(r"\b(?:using\s+(?:namespace\s+)?|namespace\s+\w+\s*=\s*)(?:::)?strata\s*::\s*(\w+)").finditer(code):
        if m.group(1) in families:
            yield m.start(), "`%s` hides which engine a call runs" % " ".join(m.group().split())


def check_refusal(code, spans):
    """classify_model in the switch: ModelCheck::Refused must lead to a return of 2."""
    for start, end in spans:
        if not re.compile(r"\bclassify_model\s*\(").search(code, start, end):
            continue
        for m in re.compile(r"\bModelCheck::Refused\b").finditer(code, start, end):
            stop = declaration_end(code, code.find(")", m.end()) + 1 or m.end())
            case = re.compile(r"\s*:").match(code, m.end())
            if case:
                body = re.compile(r"\b(?:case|default)\b|\}").search(code, case.end())
                part = code[case.end():body.start() if body else end]
            else:
                part = code[stop:match_brace(code, stop)] if stop < len(code) and code[stop] == "{" else code[m.end():stop + 1]
            if re.search(r"\breturn\s+2\s*;", part):
                break
        else:
            return "THE FAMILY SWITCH calls classify_model, and nothing returns 2 on ModelCheck::Refused"
    return ""


def check_registry(tree):
    out = []
    cmake = CMake(tree, out)
    exes, macros = cmake.exes, cmake.macros
    for rel in (FAMILY_HEADER, GENERATE):
        if not tree.exists(rel):
            out.append(Violation("registry", rel, "not found"))
    if not (tree.exists(FAMILY_HEADER) and tree.exists(GENERATE)):
        return out, exes
    registry = Registry(tree, out)
    raw, code = tree.text(GENERATE), tree.code(GENERATE)
    text = without_comments(raw)
    plain = without_directives(code)
    switch = [b for b in (block_after(plain, m.end()) for m in re.finditer(SWITCH_MARK, raw)) if b]
    flag = re.search(r'"--families"', text)
    listing = block_after(plain, flag.end()) if flag else None
    if not switch:
        out.append(Violation("registry", GENERATE, "no block marked `%s`" % SWITCH_MARK))
    if listing is None:
        out.append(Violation("registry", GENERATE, "no `--families` block"))
    if not switch or listing is None:
        return out, exes
    for pos, why in swallowed(plain):
        out.append(Violation("registry", "%s:%d" % (GENERATE, line_of(code, pos)), why))
    why = check_refusal(plain, switch)
    if why:
        out.append(Violation("registry", GENERATE, why))
    for pos, why in check_outside(plain, switch, tree.families()):
        out.append(Violation("registry", "%s:%d" % (GENERATE, line_of(code, pos)), why))
    if not any(re.compile(r"\bclassify_model\s*\(").search(plain, a, b) for a, b in switch):
        if any(d.variants for d in dispatches(plain, switch)):
            out.append(Violation("registry", GENERATE, "%s dispatches on a ModelVariant, and does not call classify_model" % SWITCH_MARK))

    # the directives of the whole file and the text of the blocks, nothing else: what the configurations below evaluate
    spans = sorted(switch + [listing])
    keep = sorted([(m.start(), m.end() + 1) for m in _DIRECTIVE.finditer(code)] + spans)

    def slim(t):
        parts, at = [], 0
        for a, b in keep:
            parts.append(_spaces(t[at:a]) if a > at else "")
            if b > at:
                parts.append(t[max(a, at):b])
                at = b
        parts.append(_spaces(t[at:]))
        return "".join(parts)
    slim_code, slim_text = slim(code), slim(text)
    # collapse the blank lines between the blocks, so that a view costs the size of the blocks (line numbers are not used below)
    lines = [(c, t) for c, t in zip(slim_code.split("\n"), slim_text.split("\n")) if c.strip() or t.strip()]
    mini_code, mini_text = "\n".join(c for c, _t in lines), "\n".join(t for _c, t in lines)

    def locate(spans_of):
        marks = []
        for a, _b in spans_of:
            skipped = sum(len(c) + 1 for c, t in zip(slim_code[:a].split("\n")[:-1], slim_text[:a].split("\n")[:-1]) if not (c.strip() or t.strip()))
            marks.append(a - skipped)
        return marks
    mini_plain = without_directives(mini_code)
    mini_switch = [(p, match_brace(mini_plain, p)) for p in locate(switch)]
    mini_list = locate([listing])[0]
    mini_list = (mini_list, match_brace(mini_plain, mini_list))

    def view(defined):
        live_code, live_text = only_live(mini_code, mini_code, defined), only_live(mini_text, mini_code, defined)
        listed = {w for s in re.findall(r'"((?:[^"\\]|\\.)*)"', live_text[mini_list[0]:mini_list[1]])
                  for w in re.sub(r"\\[nrt]", " ", s).split() if "%" not in w}
        return dispatches(live_code, mini_switch), listed

    def family_of(d):
        """The ModelFamily a dispatch is on, or None."""
        fams = d.families | {f for f in (registry.family_of_variant(v) for v in d.variants) if f}
        return next(iter(fams)) if len(fams) == 1 else None

    every = dispatches(mini_plain, mini_switch)
    base = {registry.arch_of[f] for f in registry.runs if f in registry.arch_of}
    full, listed = view(macros)

    # every dispatch, compiled in or not: on the model its directory runs, named with == or case
    runs, reached_variants = {}, {}
    for d in every:
        where = "%s: the dispatch to %s::run" % (GENERATE, d.namespace)
        fam = family_of(d)
        runs.setdefault(d.namespace, set()).add(fam)
        for p in dict.fromkeys(d.problems):
            out.append(Violation("registry", where, "its condition has %s; name the model with == or case" % p))
        if fam is None:
            out.append(Violation("registry", where, "its condition names %s" % (
                "several families" if d.families or d.variants else "no ModelFamily / ModelVariant")))
            continue
        if fam not in registry.arch_of:
            out.append(Violation("registry", where, "is on ModelFamily::%s, which %s does not register" % (fam, FAMILY_HEADER)))
            continue
        unknown = sorted(v for v in d.variants if v not in registry.variants)
        want = FAMILY_MODELS.get(d.namespace)
        if unknown:
            out.append(Violation("registry", where, "is on ModelVariant::%s, which %s does not have" % (unknown[0], FAMILY_HEADER)))
        elif want is None:
            out.append(Violation("registry", where, "%s is not in FAMILY_MODELS" % d.namespace))
        elif want[0] != fam:
            out.append(Violation("registry", where, "is on ModelFamily::%s, and engine/src/%s runs ModelFamily::%s" % (fam, d.namespace, want[0])))
        elif registry.variants_of(fam) and not d.variants:
            out.append(Violation("registry", where, "ModelFamily::%s has variants: name the ones it runs (== ModelVariant::...)" % fam))
        elif d.variants - set(want[1]):
            out.append(Violation("registry", where, "is on ModelVariant::%s, and engine/src/%s runs %s" % (
                sorted(d.variants - set(want[1]))[0], d.namespace, ", ".join(want[1]) or "no variant")))
        else:
            reached_variants.setdefault(fam, set()).update(d.variants)
    for fam in sorted(reached_variants):
        for v in registry.variants_of(fam):
            if v not in reached_variants[fam]:
                out.append(Violation("registry", GENERATE, "ModelFamily::%s is dispatched, and ModelVariant::%s to no engine" % (fam, v)))

    live = {d.namespace for d in full}
    for exe in sorted(exes.values(), key=lambda e: e.name):
        ns = exe.family
        if exe.main:
            m = re.search(r"\b(\w+)::run\s*\(", tree.code(exe.main))
            ns = m.group(1) if m else ns
            if ns != exe.family:
                out.append(Violation("registry", exe.name, "%s runs %s::run, and its directory is engine/src/%s" % (exe.main, ns, exe.family), exe.name))
        if ns in live:
            for fam in sorted(f for f in runs[ns] if f in registry.arch_of):
                if registry.arch_of[fam] not in listed:
                    out.append(Violation("registry", exe.name, "`strata --families` does not list \"%s\" (engine/src/%s)"
                                         % (registry.arch_of[fam], exe.family), exe.name))
        elif ns in runs:
            out.append(Violation("registry", exe.name, "the dispatch to %s::run in %s is compiled out: no STRATA_HAVE_* that strata is "
                                 "compiled with (%s) lets it in" % (ns, GENERATE, ", ".join(sorted(macros)) or "none"), exe.name))
        else:
            out.append(Violation("registry", exe.name, "engine/src/%s has an executable, but %s in %s does not dispatch to %s::run, "
                                 "and so `strata --families` does not offer its architecture" % (exe.family, SWITCH_MARK, GENERATE, ns),
                                 exe.name, legacy=True))

    # --families against the switch, for every combination of the macros the blocks and what is around them test
    tested = sorted({n for n in re.findall(r"\bSTRATA_HAVE_\w+", mini_code)
                     if n in macros or any(n in mini_code[a:b] for a, b in mini_switch + [mini_list])})
    if len(tested) <= 10:
        configs = [set(c) for k in range(len(tested) + 1) for c in itertools.combinations(tested, k)]
    else:
        configs = [set(), set(tested)] + [{m} for m in tested] + [set(tested) - {m} for m in tested]
    told = set()
    for cfg in configs:
        got, says = view(cfg)
        want = base | {registry.arch_of[f] for f in (family_of(d) for d in got) if f in registry.arch_of}
        if says != want and (frozenset(says), frozenset(want)) not in told:
            told.add((frozenset(says), frozenset(want)))
            out.append(Violation("registry", GENERATE, "built with %s, `strata --families` lists {%s} and the family switch runs {%s}" % (
                ", ".join(sorted(cfg)) or "no STRATA_HAVE_*", " ".join(sorted(says)), " ".join(sorted(want)))))
    return out, exes


# ------------------------------------------------------------------------------------------------------------ 4: flags

def check_flags(tree):
    """Model flags in shared code, and how many lines with is_mla a family has."""
    out, lines = [], {}
    families = tree.families()
    for rel in tree.sources():
        kind, name = owner(rel, families)
        if kind == "shared":
            continue
        for n, line in enumerate(tree.text(rel).split("\n"), 1):
            m = _FLAG.search(line)
            if m and kind in ("common", "adapters"):
                out.append(Violation("flags", "%s:%d" % (rel, n), "shared code has %s" % m.group()))
            if kind == "family" and name in FLAG_LINES and _MLA_FLAG.search(line):
                lines.setdefault(name, []).append("%s:%d" % (rel, n))
    for name, limit in sorted(FLAG_LINES.items()):
        have = lines.get(name, [])
        if len(have) > limit:
            out.append(Violation("flags", have[limit], "engine/src/%s has %d lines with is_mla, at most %d" % (name, len(have), limit)))
    return out


# ------------------------------------------------------------------------------------------------------------- main

def run(root, allowlist=()):
    """(violations, allowed violations, summary) of a checkout."""
    tree = Tree(root)
    allow = set(allowlist)
    if not os.path.isdir(tree.path("engine/src")):
        return [Violation("registry", "engine/src", "not found")], [], ""
    inc, reached = check_includes(tree)
    ker, kernels = check_kernels(tree, reached)
    reg, exes = check_registry(tree)
    bad, allowed = inc + ker + check_flags(tree), []
    for v in reg:
        (allowed if v.legacy and v.name in allow else bad).append(v)
    for name in sorted(allow):
        if name not in exes:
            bad.append(Violation("registry", name, "is in LEGACY_DISPATCH_ALLOWLIST and is no family executable of the CMake files: remove it"))
        elif not any(v.legacy and v.name == name for v in reg):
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
