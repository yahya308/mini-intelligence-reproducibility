"""Fixed E05 input views and difficulty question. Coordinates are tokenizer IDs."""

TOKEN_BUDGET = 423
DIFFICULTY_INSTRUCTIONS = (
    "How difficult would this query be for a typical 7-9B language model "
    "to answer correctly? Classify the task without solving it."
)
DIFFICULTY_OPTIONS = {
    "easy": "routine recall or one straightforward step",
    "medium": "several familiar steps or some domain knowledge",
    "hard": "non-routine reasoning, many constraints, or specialist knowledge",
}


def query_views(token_ids):
    prefix = tuple(token_ids[:TOKEN_BUDGET])
    if len(token_ids) <= TOKEN_BUDGET:
        return prefix, prefix
    return prefix, tuple(token_ids[:211]) + tuple(token_ids[-212:])


def difficulty_question(order):
    # Cyclic permutations ensure every label appears once in each position.
    names = list(DIFFICULTY_OPTIONS)
    ordered = names[order:] + names[:order]
    return {"difficulty": {
        "type": "choice",
        "instructions": DIFFICULTY_INSTRUCTIONS,
        "criteria": {name: DIFFICULTY_OPTIONS[name] for name in ordered},
    }}

