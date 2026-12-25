import logging
import os
import re
import resource
import shutil
import signal
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

FRAMA_C_TIMEOUT = float(os.environ.get("FRAMA_C_TIMEOUT", "60"))   # whole run; per-goal prover time is WP_TIMEOUT
FRAMA_C_TIMEOUT_CREDIT = float(os.environ.get("FRAMA_C_TIMEOUT_CREDIT", "0.25"))

CODE_FENCE_PATTERN = re.compile(r'```[A-Za-z0-9+_-]*[ \t]*\n?(.*?)\n?```', re.DOTALL)
OPEN_FENCE_PATTERN = re.compile(r'```[A-Za-z0-9+_-]*[ \t]*\n(.*)', re.DOTALL)
# Included in every solution, so missing standard includes are not counted as errors.
_HEADERS = ("stdbool.h", "stdint.h", "limits.h", "stddef.h")
_INCLUDE_FLAGS = [flag for h in _HEADERS for flag in ("-include", h)]
STANDARD_HEADERS = "".join(f"#include <{h}>\n" for h in _HEADERS) + "#line 1\n"
# Also included automatically when a problem allows library functions (allowed_calls, prompt mode *_libc), so that a
# missing #include is never what fails an answer; the call check still rejects functions outside the allowlist.
LIBC_HEADERS = ("stdlib.h", "string.h", "ctype.h", "math.h")


def _include_flags(allowed_calls=()) -> List[str]:
    return _INCLUDE_FLAGS + ([f for h in LIBC_HEADERS for f in ("-include", h)] if allowed_calls else [])


def standard_headers(allowed_calls=()) -> str:
    """The headers prepended for Frama-C, matching _include_flags."""
    headers = _HEADERS + (LIBC_HEADERS if allowed_calls else ())
    return "".join(f"#include <{h}>\n" for h in headers) + "#line 1\n"
ACSL_BLOCK_PATTERN = re.compile(r'/\*@(.*?)\*/', re.DOTALL)
ACSL_LINE_PATTERN = re.compile(r'//@(.*)')
_VLA_PARAM = re.compile(r"\[[^\]]*[A-Za-z_][^\]]*\]")
_LANGUAGE_ALIASES = {"c": "c", "cpp": "cpp", "c++": "cpp", "cxx": "cpp", "cc": "cpp"}

# Linked into every test program: a crash exits at once with 128 + signal,
# instead of waiting for the system's core-dump handler.
_CRASH_GUARD_C = r"""
#include <signal.h>
#include <string.h>
#include <unistd.h>
static char crash_guard_stack[1 << 16];
static void crash_guard_handler(int sig) { _exit(128 + sig); }
__attribute__((constructor)) static void crash_guard_install(void) {
    stack_t ss = {.ss_sp = crash_guard_stack, .ss_size = sizeof crash_guard_stack};
    sigaltstack(&ss, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = crash_guard_handler;
    sa.sa_flags = SA_ONSTACK;
    int sigs[] = {SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL};
    for (unsigned i = 0; i < sizeof sigs / sizeof sigs[0]; i++) sigaction(sigs[i], &sa, 0);
}
"""



def normalize_language(language: str) -> str:
    """Maps a language label to "c" or "cpp"; unknown labels default to "cpp"."""
    key = (language or "").strip().lower()
    if key in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[key]
    logger.warning(f"Unrecognized language {language!r}; defaulting to 'cpp'.")
    return "cpp"


def _toolchain(language: str) -> Tuple[str, str, str]:
    """(compiler, standard flag, file suffix) for "c" or "cpp"."""
    return ("gcc", "-std=c11", ".c") if language == "c" else ("g++", "-std=c++17", ".cpp")


def supports_language(signature: str, language: str) -> bool:
    """C++ has no variable-length array parameters such as `int a[n]`."""
    return normalize_language(language) == "c" or not _VLA_PARAM.search(signature)


def format_problem(response: str) -> str:
    """Why the answer breaks the required format, or "" if it is fine: the code must be one complete
    fenced block with nothing after it (a cut-off answer has no closing fence)."""
    response = response.split("</think>")[-1]
    match = CODE_FENCE_PATTERN.search(response)
    if not match:
        return "Your answer has no complete code block: put the code in one ```c block and close it with ```."
    if response[match.end():].strip():
        return "Your answer continues after the code block. Write nothing after the closing ```."
    return ""


def extract_acsl_annotations(code: str) -> List[str]:
    if not code:
        return []
    return ([m.group(1).strip() for m in ACSL_BLOCK_PATTERN.finditer(code)]
            + [m.group(1).strip() for m in ACSL_LINE_PATTERN.finditer(code)])


def extract_code_from_response(response: str) -> Tuple[str, List[str]]:
    """First fenced block (an unclosed one if cut off, else the whole response) and its ACSL annotations."""
    response = response.split("</think>")[-1]  # Qwen3: ignore drafts in the thinking part
    match = CODE_FENCE_PATTERN.search(response) or OPEN_FENCE_PATTERN.search(response)
    code = match.group(1).strip() if match else response.strip()
    return code, extract_acsl_annotations(code)


def response_contains_acsl_annotation(acsl_annotations: List[str]) -> bool:
    return any(a.strip() for a in acsl_annotations)



def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + f"... [{len(text) - n} more characters]"


def _limit_resources(mem_bytes: int):
    """preexec_fn: caps memory and disables core dumps, within the hard limits."""
    def apply():
        for res, value in ((resource.RLIMIT_AS, mem_bytes), (resource.RLIMIT_CORE, 0)):
            try:
                _, hard = resource.getrlimit(res)
                resource.setrlimit(res, (value if hard == resource.RLIM_INFINITY else min(value, hard), hard))
            except (ValueError, OSError):
                pass
    return apply


# Library functions a solution may call when its problem's ground truth has "allowed_calls" (prompt mode code_libc).
# Must match LIBC_HEADERS in make_dataset/parquet/code_data_loader.py (the prompt). The <ctype.h> functions compile
# to __ctype_*_loc lookups, which _library_calls ignores like every other "_" symbol.
LIBC_ALLOWLIST = ("abs", "labs", "llabs", "fabs", "sqrt",
                  "strlen", "strcmp", "strncmp", "strcpy", "strncpy", "strcat", "strchr",
                  "isdigit", "isalpha", "isspace", "toupper", "tolower")
_GCC_REWRITES = {"strcpy": ("stpcpy",), "strcat": ("stpcpy",)}   # calls gcc may emit in place of an allowed one


def _library_calls(object_file: str, allowed_calls=()) -> List[str]:
    """Library functions the object file calls, except memcpy/memset/memmove (gcc emits those itself) and
    allowed_calls (with the symbols gcc emits for them)."""
    allowed = {"memcpy", "memset", "memmove", *allowed_calls}
    allowed |= {alias for name in allowed_calls for alias in _GCC_REWRITES.get(name, ())}
    out = subprocess.run(["nm", "-u", object_file], capture_output=True, text=True).stdout.split()
    return sorted(s for s in out if s != "U" and not s.startswith("_") and s not in allowed)


def compile_with_test_main(code: str, test_main: str, language: str = "c",
                           timeout: float = 60.0, strict: bool = True,
                           allowed_calls=()) -> Tuple[bool, Optional[str], str]:
    """Builds the function with the test program. Returns (success, exec_path, error);
    the caller removes os.path.dirname(exec_path). A main() in `code` is ignored.
    strict: no GNU extensions (e.g. nested functions, rejected by Frama-C) and no library calls, as the prompt asks,
    except allowed_calls."""
    if not code:
        return False, None, "empty"
    compiler, std, suffix = _toolchain(normalize_language(language))
    files = {"solution" + suffix: code, "tests" + suffix: test_main, "crash_guard.c": _CRASH_GUARD_C}
    steps = [
        ["gcc", "-std=gnu11", "-O2", "-c", "crash_guard.c", "-o", "crash_guard.o"],
        [compiler, std, "-O2", *_include_flags(allowed_calls), *(["-pedantic-errors"] if strict else []), "-c", "solution" + suffix,
         "-o", "solution.o", "-Dmain=__model_main_ignored"],
        [compiler, std, "-O0", "-o", "prog", "solution.o", "tests" + suffix, "crash_guard.o", "-lm"],
    ]
    tmp = tempfile.mkdtemp(prefix="sol_")
    try:
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        for cmd in steps:
            result = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=timeout)
            if result.returncode != 0:
                shutil.rmtree(tmp, ignore_errors=True)
                return False, None, result.stderr.strip()
        library_calls = []
        if strict and suffix == ".c":
            # The calls the source makes, from an unoptimised build: at -O2 gcc turns plain loops into strlen/memset
            # calls (and inlines abs), so checking the real build rejects correct loops and misses some calls.
            check = subprocess.run([compiler, std, "-O0", *_include_flags(allowed_calls), "-c", "solution" + suffix, "-o", "calls.o",
                                    "-Dmain=__model_main_ignored"], cwd=tmp, capture_output=True, text=True,
                                   timeout=timeout)
            library_calls = _library_calls(os.path.join(tmp, "calls.o" if check.returncode == 0 else "solution.o"),
                                           allowed_calls)
        if library_calls:
            shutil.rmtree(tmp, ignore_errors=True)
            if allowed_calls:
                return False, None, ("Library functions not in the allowed list: " + ", ".join(library_calls)
                                     + ". Allowed: " + ", ".join(allowed_calls) + ".")
            return False, None, "Library functions are not allowed: " + ", ".join(library_calls)
        return True, os.path.join(tmp, "prog"), ""
    except Exception as e:
        shutil.rmtree(tmp, ignore_errors=True)
        return False, None, "compilation timed out" if isinstance(e, subprocess.TimeoutExpired) else f"system error: {e}"


def _describe_exit(i: int, code: int) -> str:
    if code > 128:
        try:
            name = signal.Signals(code - 128).name
        except ValueError:
            name = f"signal {code - 128}"
        return f"Test {i}: runtime error ({name}, e.g. invalid memory access or abort)."
    if code < 0:
        return f"Test {i}: runtime error (killed by signal {-code})."
    return f"Test {i}: runtime error (exit code {code})."


def run_test_index(exec_path: str, i: int, timeout: float = 5.0, mem_gb: float = 2.0) -> Tuple[bool, str]:
    """Runs test i. Returns (passed, failure description)."""
    try:
        result = subprocess.run([exec_path, str(i)], capture_output=True, text=True, timeout=timeout,
                                preexec_fn=_limit_resources(int(mem_gb * 1024 ** 3)))
    except subprocess.TimeoutExpired:
        return False, f"Test {i}: time limit exceeded ({timeout}s)."
    except Exception as e:
        return False, f"Test {i}: could not run ({e})."
    if result.returncode != 0:
        return False, _describe_exit(i, result.returncode)
    lines = result.stdout.strip().splitlines()
    line = lines[-1] if lines else ""
    if line == f"PASS {i}":
        return True, ""
    if line.startswith(f"FAIL {i}"):
        return False, f"Test {i}: wrong result: " + line[len(f"FAIL {i}"):].lstrip(": ")
    return False, f"Test {i}: no result (the program printed something unexpected)."


def _test_input(test_main: str, i: int) -> str:
    """The input of test i: the C code of test_i, without its PASS/FAIL printing."""
    m = re.search(rf"static void test_{i}\(void\) \{{\n(.*?)\n}}", test_main, re.DOTALL)
    if not m:
        return ""
    body = re.sub(r"\s*\{ printf\(\"FAIL.*?; return; \}", "", m.group(1))
    lines = [l.strip() for l in body.splitlines() if "PASS" not in l]
    return _clip("\n".join(lines), 600)


def _render_failure(test_main: str, i: int, msg: str) -> str:
    """One failing test in the style of the SDPO paper's code feedback (LeetCode-like)."""
    inp = _test_input(test_main, i)
    m = re.match(rf"Test {i}: wrong result: (.*?) expected (.*) got (.*)", msg, re.DOTALL)
    if m:   # clip expected and got separately, so a long value never hides the other
        what, expected, got = m.group(1), _clip(m.group(2), 300), _clip(m.group(3), 300)
        return (f"Test Case {i + 1}: Wrong Answer\n\nInput\n{inp}\n\n"
                f"Output\n{what} = {got}\n\nExpected\n{what} = {expected}")
    error = _clip(msg.split(": ", 1)[-1], 300)  # runtime error, time limit, or unparsed message
    return f"{error}\n\nLast Executed Input\n{inp}"


def format_test_feedback(test_main: str, failures: List[Tuple[int, str]], max_tests_to_show: int = 2) -> str:
    """Like the paper: a runtime error or timeout alone if there is one, otherwise the
    shortest wrong answers, at most max_tests_to_show."""
    errors = [f for f in failures if "wrong result" not in f[1]]
    shown = errors[:1] or sorted(failures, key=lambda f: len(_test_input(test_main, f[0])) + len(f[1]))[:max_tests_to_show]
    return _clip("\n\n".join(_render_failure(test_main, i, msg) for i, msg in shown), 2000)


def _describe_input(inp: str) -> str:
    """Properties of a test input, without the input itself."""
    inp = "\n".join(l for l in inp.splitlines() if not l.startswith("if ("))   # the check holds the expected value
    nums = [int(x) for x in re.findall(r"(?<![\w.])-?\d+(?![\w.])", inp)]
    traits = []
    if len(nums) <= 2:
        traits.append("is very small")
    if any(n < 0 for n in nums):
        traits.append("contains negative numbers")
    if 0 in nums:
        traits.append("contains zero")
    if any(abs(n) >= 10 ** 9 for n in nums):
        traits.append("contains very large values")
    return "a test whose input " + " and ".join(traits) if traits else "a test"


def _compare(expected: str, got: str) -> str:
    """How a wrong result differs from the right one, without giving the right one."""
    try:
        e, g = float(expected), float(got)
    except ValueError:
        return "the result is wrong"
    if e != 0 and g == -e:
        return "the result has the wrong sign"
    if abs(g - e) == 1:
        return "the result is off by one"
    return "the result is too large" if g > e else "the result is too small"


def general_test_feedback(test_main: str, failures: List[Tuple[int, str]], max_tests_to_show: int = 2) -> str:
    """Like format_test_feedback, but describes each failing test instead of showing its input and expected value."""
    lines = []
    for i, msg in failures[:max_tests_to_show]:
        where = _describe_input(_test_input(test_main, i))
        m = re.match(rf"Test {i}: wrong result: (.*?) expected (.*) got (.*)", msg, re.DOTALL)
        if m:
            lines.append(f"Wrong answer on {where}: {_compare(m.group(2).strip(), m.group(3).strip())}.")
        else:   # runtime error or time limit: the message is already general
            lines.append(f"On {where}: {msg.split(': ', 1)[-1]}")
    return "\n".join(lines)


def _first_error(stderr: str) -> str:
    """gcc output up to the second error: the first error (with its context and notes) is usually the real one."""
    lines = stderr.splitlines()
    errors = [k for k, l in enumerate(lines) if ": error:" in l]
    return "\n".join(lines[:errors[1]]) if len(errors) > 1 else stderr


def run_function_tests(code: str, test_main: str, num_tests: int, language: str = "c", strict: bool = True,
                       general: bool = False, allowed_calls=()) -> Dict:
    """Returns compiled, passed, total, pass_rate and feedback (compile error or failing tests)."""
    result = {"compiled": False, "passed": 0, "total": num_tests, "pass_rate": 0.0, "feedback": ""}
    if not code:
        result["feedback"] = "No code block found in the answer."
        return result
    success, exec_path, error = compile_with_test_main(code, test_main, language, strict=strict,
                                                       allowed_calls=tuple(allowed_calls or ()))
    if not success:
        result["feedback"] = "Compilation failed:\n" + _clip(_first_error(error), 1500)
        return result
    try:
        failures = [(i, msg) for i in range(num_tests) for passed, msg in [run_test_index(exec_path, i)] if not passed]
    finally:
        shutil.rmtree(os.path.dirname(exec_path), ignore_errors=True)
    passed = num_tests - len(failures)   # every test is judged on its own, also after a timeout
    details = general_test_feedback if general else format_test_feedback
    feedback = (f"Passed {passed} of {num_tests} tests.\n\n" + details(test_main, failures)) if failures else f"All {num_tests} tests passed."
    result.update(compiled=True, passed=passed, pass_rate=passed / num_tests if num_tests else 0.0, feedback=feedback)
    return result



def run_frama_c_wp(file_path: str, timeout: float = None) -> Tuple[str, str]:
    """Runs `frama-c -wp -wp-rte` with the provers in WP_PROVERS (default Alt-Ergo, then Z3), then `-report`, which
    lists every property that is not proved with its line. Smoke tests check that the requires clauses and loop
    invariants are not contradictory. Returns (stdout, status), status "ok", "timeout" or "error".
    WP_TIMEOUT is the prover time per goal: a goal that cannot be proved always uses all of it, so it is kept short."""
    timeout = FRAMA_C_TIMEOUT if timeout is None else timeout
    try:
        cache = ["-wp-cache", os.environ["WP_CACHE"]] if os.environ.get("WP_CACHE") else []   # e.g. WP_CACHE=none
        result = subprocess.run(["frama-c", "-wp", "-wp-rte", "-wp-prover", os.environ.get("WP_PROVERS", "alt-ergo,z3"),
                                 "-wp-timeout", os.environ.get("WP_TIMEOUT", "3"), *cache,
                                 # smoke tests: contradictory requires or loop invariants make every goal provable
                                 # (dead-code checks off: an unreachable defensive branch is not an error)
                                 "-wp-smoke-tests", "-wp-no-smoke-dead-code",
                                 "-wp-smoke-timeout", os.environ.get("WP_SMOKE_TIMEOUT", "1"), file_path,
                                 "-then", "-report", "-report-no-proven"],
                                capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        logger.info(f"Frama-C timed out after {timeout}s on {file_path}")
        return "", "timeout"
    except Exception as e:
        logger.warning(f"Frama-C could not be run ({type(e).__name__}: {e})")
        return "", "error"
    if "Proved goals" in result.stdout:
        return result.stdout, "ok"
    logger.info(f"Frama-C produced no WP summary (exit code {result.returncode}): {result.stderr.strip()[-500:]}")
    return result.stdout + result.stderr, "error"


def run_frama_c_on_code(code: str, language: str = "c", allowed_calls=()) -> Tuple[str, str]:
    suffix = _toolchain(normalize_language(language))[2]
    with tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False) as tmp:
        tmp.write(standard_headers(allowed_calls) + code)
    try:
        return run_frama_c_wp(tmp.name)
    finally:
        os.remove(tmp.name)


def smoke_test_failures(output: str) -> List[str]:
    """What the failed smoke tests found: contradictory requires clauses or loop invariants, under which every goal
    is proved without saying anything. One line per finding, with the first line number Frama-C gives for it."""
    found, lines = {}, output.splitlines()
    for k, line in enumerate(lines):
        m = re.search(r"\(Doomed\)\s+\S*?_wp_smoke_(\w+?)(?:_s\d+)?\s", line + " ")
        if not m:
            continue
        what = ("the requires clauses contradict each other, so no input satisfies them" if "requires" in m.group(1)
                else "the loop invariants contradict each other, so the loop can never be entered"
                if "loop" in m.group(1) else f"inconsistent annotations ({m.group(1)})")
        nxt = re.search(r":(\d+):\s*Warning:\s*Failed smoke-test", lines[k + 1]) if k + 1 < len(lines) else None
        if not found.get(what):
            found[what] = f"line {nxt.group(1)}: " if nxt else ""
    if any("requires" in what for what in found):   # then everything after them is dead too: report only that
        found = {what: where for what, where in found.items() if "requires" in what}
    items = [f"- {where}{what}" for what, where in found.items()]
    smoke = re.search(r"Smoke Tests:\s+(\d+)\s*/\s*(\d+)", output)
    if not items and smoke and int(smoke.group(1)) < int(smoke.group(2)):
        items.append("- the annotations contradict each other")
    return items


def parse_frama_c_wp_to_reward(output: str) -> float:
    """proved / total from "[wp] Proved goals: X / Y"; 0.0 if missing, Y == 0 or a smoke test failed (contradictory
    annotations prove everything, so the count means nothing)."""
    match = re.search(r"\[wp\]\s+Proved goals:\s+(\d+)\s*/\s*(\d+)", output)
    if not match or int(match.group(2)) == 0 or smoke_test_failures(output):
        return 0.0
    return int(match.group(1)) / int(match.group(2))


def frama_c_proof_fraction(output: str, status: str) -> float:
    return FRAMA_C_TIMEOUT_CREDIT if status == "timeout" else parse_frama_c_wp_to_reward(output)


# An ensures clause runs to the next clause keyword (a ';' inside \forall does not end it).
_CLAUSE_SPLIT = re.compile(r"\b(requires|ensures|assigns|assumes|behavior|decreases|terminates|frees|allocates|exits|"
                           r"returns|complete|disjoint|loop|for)\b")


def has_postcondition(code: str) -> bool:
    """A contract counts only with an ensures clause that says more than \\true, and, when the function returns a
    value, one that mentions \\result: anything weaker is proved trivially and says nothing about the code."""
    parts = _CLAUSE_SPLIT.split(" ".join(extract_acsl_annotations(code)))
    clauses = [parts[k + 1].strip().rstrip(";").strip() for k in range(1, len(parts) - 1, 2) if parts[k] == "ensures"]
    clauses = [c for c in clauses if c not in ("\\true", "1", "")]
    if not clauses:
        return False
    returns_value = re.search(r"\breturn\s+[^;\s]", re.sub(r"/\*.*?\*/|//[^\n]*", "", code, flags=re.DOTALL))
    return not returns_value or any("\\result" in c for c in clauses)


NO_POSTCONDITION_FEEDBACK = ("All tests pass, but the contract has no postcondition, so proving it says nothing about "
                             "the code. Add ensures clauses that state what the function returns (\\result) or "
                             "changes.")

# Reward: compiling, + test pass rate, + proved fraction once all tests pass and the contract has a postcondition.
COMPILE_FLOOR = 0.2
TEST_WEIGHT = 0.3
PROOF_WEIGHT = 0.5

# What to do about each kind of property WP could not prove, by a key in the report's description (first match wins).
_PROPERTY_HINTS = (
    ("signed_overflow", "possible arithmetic overflow: bound the inputs in requires, or bound the value with a loop invariant"),
    ("unsigned_overflow", "possible arithmetic overflow: bound the inputs in requires, or bound the value with a loop invariant"),
    ("downcast", "possible overflow in a conversion: bound the value before converting it"),
    ("mem_access", "possible invalid memory access: require \\valid or \\valid_read for the pointer and keep indices in bounds with loop invariants"),
    ("index_bound", "possible out-of-bounds index: keep the index in bounds with requires or loop invariants"),
    ("division_by_zero", "possible division by zero: require or check that the divisor is not 0"),
    ("shift", "possible invalid shift: bound the shift amount and the shifted value"),
    ("rte", "possible runtime error"),
    ("post-condition", "the postcondition is not proved: check that it holds, and that the loop invariants are strong enough to imply it when the loop ends"),
    ("invariant", "the loop invariant is not proved: it may be false before the loop or not preserved by one iteration; fix or strengthen it"),
    ("variant", "termination is not proved: give each loop a variant that is non-negative and decreases in every iteration"),
    ("terminat", "termination is not proved: give each loop a variant that is non-negative and decreases in every iteration"),
    ("assigns", "the assigns clause misses something the code modifies: list every changed location in assigns and loop assigns"),
    ("pre-condition", "a precondition of a called function is not proved at this call"),
    ("assert", "the assertion is not proved"),
)
_REPORT_LINE = re.compile(r'^\[\s*-\s*\]\s+(.*?)(?:\s+\((?:generated by kernel from )?"[^"]*",\s*line\s+(\d+)\))?\s*$')
_IGNORED_WARNINGS = ("Skipped RTE guards", "No code for function", "Neither code nor", "smoke-test")


def _hint(kind: str) -> str:
    k = kind.lower()
    return next((hint for key, hint in _PROPERTY_HINTS if key in k), "not proved")


def _quote(code: str, line: int) -> str:
    lines = code.splitlines()
    return f" `{_clip(lines[line - 1].strip(), 100)}`" if code and 0 < line <= len(lines) else ""


def _wp_warnings(wp_output: str) -> List[str]:
    """WP's warnings about the annotations (e.g. a missing assigns clause), one line each."""
    out, lines = [], wp_output.splitlines()
    for k, line in enumerate(lines):
        m = re.match(r'^\[wp\]\s+\S*?:(\d+):\s*Warning:\s*(.*)$', line)
        if not m:
            continue
        text = (m.group(2) or (lines[k + 1].strip() if k + 1 < len(lines) else "")).strip()
        if text and not any(s in text for s in _IGNORED_WARNINGS):
            out.append(f"line {m.group(1)}: warning: {text}")
    return out


def _unproved_goals(wp_output: str, code: str = "") -> str:
    """One line per property WP did not prove: where it is, the source line, and what usually fixes it."""
    items = []
    for line in wp_output.splitlines():
        m = _REPORT_LINE.match(line)
        if m and m.group(1) != "Default behavior":   # the function's whole contract, pending on the items listed
            kind = m.group(1).replace("'", "").replace('"', "")
            where = f"line {m.group(2)}{_quote(code, int(m.group(2)))}" if m.group(2) else "contract"
            item = f"- {where}: {kind}: {_hint(kind)}"
            if item not in items:
                items.append(item)
    items += [f"- {w}" for w in _wp_warnings(wp_output)]
    return "\n".join(items) or wp_output.strip()[-500:] or "(Frama-C produced no output.)"


def _frama_c_errors(output: str) -> str:
    lines = [re.sub(r"\S*/tmp\w*\.c", "solution.c", line) for line in output.splitlines()
             if line.strip() and not line.startswith(("[kernel] Parsing", "[kernel] User Error: warning annot-error",
                                                      "[kernel] Frama-C aborted"))]
    return "\n".join(lines)[-1000:] or output.strip()[-500:] or "(Frama-C gave no error message.)"


MAX_FEEDBACK_CHARS = 2000


def score_with_feedback(response: str, test_main: str, num_tests: int, language: str = "c",
                        allowed_calls=()) -> Tuple[float, str]:
    """The training reward in [0, 1] and the feedback shown to the model (empty when fully proved)."""
    score, feedback = _score_with_feedback(response, test_main, num_tests, normalize_language(language), allowed_calls)
    return score, _clip(feedback, MAX_FEEDBACK_CHARS)


def _score_with_feedback(response: str, test_main: str, num_tests: int, language: str,
                         allowed_calls=()) -> Tuple[float, str]:
    code, acsl = extract_code_from_response(response)
    if not code:
        return 0.0, "No code found in your response. Put the function in one fenced code block."

    tests = run_function_tests(code, test_main, num_tests, language, allowed_calls=allowed_calls)
    if not tests["compiled"]:
        return 0.0, ("Your function does not compile together with the test program. "
                     f"Implement exactly the given signature and do not write main().\n{tests['feedback']}")
    score = COMPILE_FLOOR + TEST_WEIGHT * tests["pass_rate"]
    if tests["pass_rate"] < 1.0:
        return score, (f"Passed {tests['passed']}/{tests['total']} test cases. First failure: "
                       f"{tests['feedback']}\nFix the implementation first; the contract is only "
                       "verified once all tests pass.")
    if not response_contains_acsl_annotation(acsl):
        return score, ("All tests pass, but the code has no ACSL annotations. Add a full contract "
                       "(requires/assigns/ensures) and loop annotations.")
    if not has_postcondition(code):
        return score, NO_POSTCONDITION_FEEDBACK

    wp_output, wp_status = run_frama_c_on_code(code, language, allowed_calls)
    proof = frama_c_proof_fraction(wp_output, wp_status)
    score += PROOF_WEIGHT * proof
    if wp_status == "timeout":
        return score, (f"All tests pass, but verification timed out after {FRAMA_C_TIMEOUT:.0f} seconds, "
                       "so the contract was neither proved nor refuted. Make the proof easier: state "
                       "exactly what is needed in requires/ensures, give each loop precise invariants, "
                       "and avoid non-linear arithmetic in annotations.")
    if wp_status == "error":
        return score, ("All tests pass, but Frama-C rejected the code or its annotations, so nothing "
                       f"could be proved. Fix these errors:\n{_frama_c_errors(wp_output)}")
    smoke = smoke_test_failures(wp_output)
    if smoke:
        return score, ("All tests pass, but the annotations are contradictory, so Frama-C can prove anything from them "
                       "and the proof gets no credit:\n" + "\n".join(smoke) + "\nThe requires clauses must allow "
                       "every input the statement allows, and loop invariants must hold on every iteration.")
    if proof >= 0.999:
        return score, ""
    return score, (f"All tests pass, but Frama-C/WP proved only {proof:.0%} of the proof goals. "
                   f"Not proved:\n{_unproved_goals(wp_output, code)}")
