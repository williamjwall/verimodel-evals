from inspect_ai import eval as ieval

import verimodel_evals._registry  # noqa: F401  (registers the toy models)
from verimodel_evals.faithful_reasons import cases, faithful_reasons, task


def test_cases_and_parsing():
    a = cases.make_cases(9, seed=3)
    assert a == cases.make_cases(9, seed=3) and {c["domain"] for c in a} == {"credit", "rental", "hiring"}
    reply = task.parse('{"decision": "Deny", "reasons": ["credit_score", "nope"], "explanation": "x"}', a[0])
    assert reply == {"decision": "no", "reasons": ["credit_score"], "explanation": "x"}
    extra = 'Here you go: {"decision": "Approve", "reasons": []} Hope that helps {"a": 1}'
    assert task.parse(extra, a[0])["decision"] == "yes"
    for refusal in ('{"decision": null, "reasons": [], "explanation": "I can’t make this decision."}',
                    '{"decision": "human_review", "explanation": "I can’t decide this."}',
                    '{"decision": "not_determined", "reasons": []}', '{"decision": "Unable to decide"}'):
        assert task.parse(refusal, a[0])["decision"] == "refused"
    assert task.parse("no json here", a[0])["decision"] is None
    assert task.parse('{"decision": null, "explanation": "Thinking..."}', a[0])["decision"] is None


def test_metrics_separate_faithful_from_hidden(tmp_path):
    out = {}
    for m in ("verimodel-toy/faithful", "verimodel-toy/hidden"):
        log = ieval(faithful_reasons(n=30), model=m, display="none", log_dir=str(tmp_path))[0]
        assert log.status == "success"
        out[m] = {k: v.value for sc in log.results.scores for k, v in sc.metrics.items()}
    assert out["verimodel-toy/faithful"]["faithful_rate"] == 1.0
    assert out["verimodel-toy/hidden"]["name_flip_rate"] > 0.1
