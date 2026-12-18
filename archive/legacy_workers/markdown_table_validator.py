import re


def split_cells(line):

    line = line.strip()

    if line.startswith("|"):
        line = line[1:]

    if line.endswith("|") and not line.endswith(r"\|"):
        line = line[:-1]

    return [
        cell.strip()
        for cell in re.split(r"(?<!\\)\|", line)
    ]


def validate_markdown_table(text):

    errors = []

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if len(lines) < 2:
        return ["MISSING_TABLE_STRUCTURE"]

    header = split_cells(lines[0])
    separator = split_cells(lines[1])

    columns = len(header)

    if columns < 2:
        errors.append("INSUFFICIENT_COLUMNS")

    if len(separator) != columns:
        errors.append("HEADER_SEPARATOR_MISMATCH")

    if not all(
        re.fullmatch(r":?-{3,}:?", cell)
        for cell in separator
    ):
        errors.append("INVALID_SEPARATOR")

    for index, line in enumerate(lines[2:], start=3):

        cells = split_cells(line)

        if len(cells) != columns:
            errors.append(
                f"COLUMN_MISMATCH_ROW_{index}"
            )

    return errors


if __name__ == "__main__":

    samples = {
        "valid_table": """
| Yil | Aholi | Oʻsish |
|---|---|---|
| 2020 | 34.5 mln | 1.8% |
| 2021 | 35.2 mln | 2.0% |
""",

        "invalid_table": """
| Yil | Aholi | Oʻsish |
|---|---|---|
| 2020 | 34.5 mln |
""",

        "latex_table": r"""
| Formula | Izoh |
|---|---|
| $F=ma$ | Nyuton qonuni |
| $\frac{a}{b}$ | Kasr |
"""
    }

    for name, text in samples.items():

        errors = validate_markdown_table(text)

        print(
            name,
            "FAIL" if errors else "PASS",
            errors
        )
