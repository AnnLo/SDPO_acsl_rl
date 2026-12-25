import json
import os
from concurrent.futures import ThreadPoolExecutor

from verl.utils.reward_score.feedback.reward_functions import (extract_code_from_response, format_problem,
                                                               response_contains_acsl_annotation, run_function_tests,
                                                               score_with_feedback)

WORKERS = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "16")) // 2)
COMPILE_WEIGHT, TEST_WEIGHT = 0.1, 0.9  # verify=False: compiling is required but earns very little by itself; max 1.0


def _score_full(solution_str, ground_truth):
    """Compilation, tests and Frama-C proof (the original reward)."""
    tests = json.loads(ground_truth)
    problem = format_problem(solution_str)
    if problem:
        return {"score": 0.0, "feedback": problem, "solved": 0.0}
    score, feedback = score_with_feedback(solution_str, tests["test_main"], tests["num_tests"], "c",
                                          tests.get("allowed_calls", ()))
    return {"score": score, "feedback": feedback, "solved": float(not feedback)}


def _score_no_verification(solution_str, ground_truth, acsl_weight, general=False):
    """Compilation and tests only; Frama-C is not run. With acsl_weight > 0, a response that also contains
    ACSL annotations gets that much extra (a format check, not a proof)."""
    gt = json.loads(ground_truth)
    problem = format_problem(solution_str)
    if problem:   # cut off, or text after the code block: no reward, whatever the code
        return {"score": 0.0, "feedback": problem, "solved": 0.0, "compiles": 0.0, "pass_rate": 0.0, "has_acsl": 0.0}
    code, acsl = extract_code_from_response(solution_str)
    tests = run_function_tests(code, gt["test_main"], gt["num_tests"], "c", general=general,
                               allowed_calls=gt.get("allowed_calls", ()))   # from the dataset (prompt mode code_libc)
    compiles, pass_rate = float(tests["compiled"]), float(tests["pass_rate"])
    has_acsl = bool(response_contains_acsl_annotation(acsl))
    score = compiles * (COMPILE_WEIGHT + TEST_WEIGHT * pass_rate) + acsl_weight * has_acsl
    solved = compiles == 1.0 and pass_rate == 1.0 and (has_acsl or acsl_weight == 0)

    feedback = ""
    if not solved:  # failing tests or compiler error, in the style of the SDPO paper
        feedback = tests["feedback"]
        if acsl_weight and not has_acsl:
            feedback += "\n\nThe response contains no ACSL contract (/*@ ... */) for the function."
    return {"score": score, "feedback": feedback, "solved": float(solved),
            "compiles": compiles, "pass_rate": pass_rate, "has_acsl": float(has_acsl)}


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos,
                        verify=True, acsl_weight=0.0, general_feedback=False, **kwargs):
    """verify=False: optimise compilation and test pass rate only (no Frama-C).
    general_feedback=True: describe failing tests instead of showing their input and expected value.
    Set from the config: custom_reward_function.reward_kwargs.verify / .acsl_weight / .general_feedback."""
    if verify:
        fn = _score_full
    else:
        fn = lambda s, g: _score_no_verification(s, g, float(acsl_weight), bool(general_feedback))
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(fn, solution_strs, ground_truths))