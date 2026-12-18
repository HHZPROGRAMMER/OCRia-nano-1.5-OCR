VISION_REASONS = {
    "NEEDS_IMAGE_REVIEW",
    "READING_ORDER_REVIEW",
    "MARKDOWN_TABLE_REVIEW",
    "NEEDS_TABLE_RECOVERY",
    "NEEDS_FORMULA_RECOVERY",
    "EMPTY_PAGE_VERIFICATION",
    "SEMANTIC_CORRUPTED"
}

TEXT_REASONS = {
    "NEEDS_CONTEXT",
    "NEEDS_ENCODING_RECOVERY",
    "CONTINUITY_MISMATCH"
}

CRITICAL_REASONS = {
    "NUMBER_REVIEW",
    "LENGTH_RATIO_REVIEW",
    "INCOMPLETE",
    "EMPTY_OUTPUT",
    "UNICODE_REPLACEMENT",
    "PRIVATE_USE_CHARACTER",
    "CONTROL_CHARACTER",
    "QUARANTINE"
}

METADATA_REASONS = {
    "LAYOUT_ARTIFACT_VERIFICATION",
    "ARTIFACT_REMOVED"
}


def route_recovery(flags):

    reasons = {
        flag["reason"]
        for flag in flags
    }

    known = (
        VISION_REASONS
        | TEXT_REASONS
        | CRITICAL_REASONS
        | METADATA_REASONS
    )

    unknown = reasons - known

    if unknown:
        return "UNKNOWN_ERROR_REVIEW"

    if reasons & VISION_REASONS:
        return "VISION_RECOVERY"

    if reasons & CRITICAL_REASONS:
        return "SOURCE_AWARE_RECOVERY"

    if reasons & TEXT_REASONS:
        return "TEXT_RECOVERY"

    if reasons & METADATA_REASONS:
        return "LAYOUT_VERIFICATION"

    return "UNFLAGGED_CANDIDATE"


if __name__ == "__main__":

    tests = [
        (
            ["NEEDS_IMAGE_REVIEW"],
            "VISION_RECOVERY"
        ),
        (
            ["NEEDS_CONTEXT"],
            "TEXT_RECOVERY"
        ),
        (
            ["NUMBER_REVIEW"],
            "SOURCE_AWARE_RECOVERY"
        ),
        (
            ["MARKDOWN_TABLE_REVIEW"],
            "VISION_RECOVERY"
        ),
        (
            ["LAYOUT_ARTIFACT_VERIFICATION"],
            "LAYOUT_VERIFICATION"
        ),
        (
            ["UNRECOGNIZED_ERROR"],
            "UNKNOWN_ERROR_REVIEW"
        ),
        (
            [],
            "UNFLAGGED_CANDIDATE"
        )
    ]

    for reasons, expected in tests:

        result = route_recovery([
            {"reason": reason}
            for reason in reasons
        ])

        assert result == expected

        print(reasons, "->", result)

    print("Recovery routing: PASS")
