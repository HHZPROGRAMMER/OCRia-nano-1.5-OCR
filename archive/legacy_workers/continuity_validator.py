def validate_continuity(pages):

    errors = []

    for current, following in zip(pages, pages[1:]):

        if following["page"] != current["page"] + 1:
            continue

        outgoing = current["continues_to_next"]
        incoming = following["continues_from_previous"]

        if outgoing != incoming:

            errors.append({
                "left_page": current["page"],
                "right_page": following["page"],
                "left_continues": outgoing,
                "right_continues": incoming,
                "status": "CONTINUITY_MISMATCH"
            })

    return errors


if __name__ == "__main__":

    pages = [
        {
            "page": 1,
            "continues_to_next": False
        },
        {
            "page": 2,
            "continues_from_previous": True
        }
    ]

    errors = validate_continuity(pages)

    print("Detected errors:", len(errors))
    print(errors)
