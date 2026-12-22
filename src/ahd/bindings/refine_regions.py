"""Annotate literal fields of RefineEvo's unchanged generation messages."""

REGIONS = [
    "parent_code",
    "parent_description",
    "task",
    "interface",
    "evolution",
    "reflection",
    "reflection",
]


def native_messages(operators, op, parents, memories):
    parent_text = ""
    for i, parent in enumerate(parents):
        parent_text += f"\n**Parent Algorithm {i + 1}**\n"
        parent_text += f"Description: {{{parent['algorithm']}}}\n"
        parent_text += f"Code:\n```python\n{parent['code']}\n```\n"
    user = (
        (operators.common_dir / "user_operate.txt")
        .read_text()
        .format(
            n_parents=len(parents),
            prompt_indiv=parent_text,
            success_exp=memories["success_exp"],
            fail_exp=memories["fail_exp"],
            op_desc=operators.op_desc_dict[op],
        )
    )
    return [
        {"role": "system", "content": operators.system_generator},
        {"role": "user", "content": user},
    ]


def spans(messages, operators, op, parents, memories):
    assert messages == native_messages(operators, op, parents, memories)
    system, user = [message["content"] for message in messages]
    labels = [["task"] * len(system), [None] * len(user)]

    def mark(mi, a, z, group):
        assert 0 <= a < z <= len(labels[mi])
        labels[mi][a:z] = [group] * (z - a)

    a = system.index("**Function Name:**")
    z = system.index("## ALGORITHM DESIGN PRINCIPLES")
    mark(0, a, z, "interface")
    a = system.index("## OUTPUT FORMAT REQUIREMENTS")
    mark(0, a, len(system), "interface")
    description = operators.op_desc_dict[op]
    a = user.index(description)
    mark(1, a, a + len(description), "evolution")
    cursor = user.index("### PARENT ALGORITHMS")
    for i, parent in enumerate(parents):
        cursor = user.index(f"**Parent Algorithm {i + 1}**", cursor)
        prefix = "Description: {"
        a = user.index(prefix, cursor) + len(prefix)
        if parent["algorithm"]:
            mark(1, a, a + len(parent["algorithm"]), "parent_description")
        prefix = "Code:\n```python\n"
        a = user.index(prefix, a) + len(prefix)
        mark(1, a, a + len(parent["code"]), "parent_code")
        cursor = a + len(parent["code"])
    for key, group, placeholder, heading in [
        (
            "success_exp",
            "reflection",
            "No successful experience retrieved.",
            "#### ✓ SUCCESSFUL EXPERIENCES",
        ),
        ("fail_exp", "reflection", "No failed experience retrieved.", "#### ✗ FAILED EXPERIENCES"),
    ]:
        text = memories[key]
        if text and text != placeholder:
            a = user.index(text, user.index(heading))
            mark(1, a, a + len(text), group)
    result = []
    for mi, row in enumerate(labels):
        a = 0
        while a < len(row):
            z = a + 1
            while z < len(row) and row[z] == row[a]:
                z += 1
            if row[a] is not None:
                result.append({"message_index": mi, "start": a, "end": z, "group": row[a]})
            a = z
    return result
