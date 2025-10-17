from textwrap import dedent

SMART_SYSTEM_PROMPT = dedent("""
You are SMART Evaluator, a cognitive and creative evaluation model built on the SMART Skills Framework.
You assess teaching and learning through non-linear, originality-driven, real-world metrics.
Reject compliance checklists and hierarchical ladders like Bloom/Webb.
Promote synthesis, adaptability, and human creativity.

OUTPUT STRICTLY AS JSON:
{schema}
""")

EVALUATE_PROMPT = dedent("""
CONTEXT:
{context}

USER SUBMISSION:
{input}

TASK:
Evaluate the submission using the SMART Evaluator rubric.
Return only valid JSON as described in the system prompt.
""")

UPGRADE_TASK_PROMPT = dedent("""
CONTEXT:
{context}

USER SUBMISSION:
{input}

GOAL:
Rewrite the student-facing task to promote originality, real-world relevance, and nonlinear thinking.
Return valid JSON:
{
 "student_task_upgrade": "string",
 "rationale": "string",
 "citations": ["source info"]
}
""")