import math
import re

EDGE_RATIO = 0.12

KNOWN_WATERMARKS = {
    "www.ziyouz.com kutubxonasi"
}


def get_number_position(page):

    number = str(page["page"])

    try:
        width = float(page["width"])
        height = float(page["height"])
    except (KeyError, ValueError, TypeError):
        return None

    if width <= 0 or height <= 0:
        return None

    candidates = []

    for item in page.get("text_items", []):

        if str(item.get("text", "")).strip() != number:
            continue

        try:
            x = float(item["x"]) / width
            y = float(item["y"]) / height
            h = float(item["height"]) / height
            font_size = float(item.get("font_size") or 0)

        except (KeyError, ValueError, TypeError):
            continue

        if not all(math.isfinite(v) for v in (x, y, h, font_size)):
            continue

        if not (0 <= x <= 1 and 0 <= y <= 1 and h > 0):
            continue

        if y + h <= EDGE_RATIO:
            edge = "top"

        elif y >= 1 - EDGE_RATIO:
            edge = "bottom"

        else:
            continue

        candidates.append({
            "x": x,
            "y": y,
            "edge": edge,
            "font": item.get("font_name"),
            "font_size": font_size
        })

    return candidates[0] if len(candidates) == 1 else None


def repeated_number_pattern(page, neighbors):

    current = get_number_position(page)

    if current is None:
        return False

    matches = set()

    for other in neighbors:

        if not 1 <= abs(other["page"] - page["page"]) <= 2:
            continue

        position = get_number_position(other)

        if position is None:
            continue

        if (
            current["edge"] == position["edge"]
            and abs(current["x"] - position["x"]) < 0.05
            and abs(current["y"] - position["y"]) < 0.02
            and current["font"] == position["font"]
            and current["font_size"] > 0
            and position["font_size"] > 0
            and abs(
                current["font_size"] - position["font_size"]
            ) <= 1.5
        ):
            matches.add(other["page"])

    return len(matches) >= 2


def preprocess_page(page, neighbors):

    original = page["text"]
    lines = original.splitlines(keepends=True)

    nonempty = [
        i for i, line in enumerate(lines)
        if line.strip()
    ]

    removed = []
    remove_indices = set()

    number = str(page["page"])

    # Page number removal with repeated layout evidence.
    candidates = [
        i for i in nonempty
        if lines[i].strip() == number
    ]

    if (
        len(candidates) == 1
        and repeated_number_pattern(page, neighbors)
    ):

        i = candidates[0]
        position = get_number_position(page)

        boundary = (
            nonempty[:3]
            if position["edge"] == "top"
            else nonempty[-3:]
        )

        if i in boundary:

            remove_indices.add(i)

            removed.append({
                "type": "PAGE_NUMBER",
                "original": lines[i],
                "line_index": i,
                "layout": position
            })

    # Known watermark: exact standalone footer only.
    for i in nonempty[-2:]:

        normalized = lines[i].strip().casefold()

        if normalized not in KNOWN_WATERMARKS:
            continue

        height = float(page.get("height") or 0)

        if height <= 0:
            continue

        matches = [
            item for item in page.get("text_items", [])
            if str(item.get("text", "")).strip().casefold()
            == normalized
        ]

        if len(matches) != 1:
            continue

        try:
            y = float(matches[0]["y"]) / height
        except (KeyError, ValueError, TypeError):
            continue

        if not 0.88 <= y <= 1:
            continue

        # Verify the same footer in a neighboring page.
        repeated = any(
            1 <= abs(other["page"] - page["page"]) <= 2
            and normalized in {
                line.strip().casefold()
                for line in other["text"].splitlines()
                if line.strip()
            }
            for other in neighbors
        )

        if repeated:

            remove_indices.add(i)

            removed.append({
                "type": "KNOWN_WATERMARK",
                "original": lines[i],
                "line_index": i
            })

    cleaned = "".join(
        line for i, line in enumerate(lines)
        if i not in remove_indices
    )

    return {
        "page": page["page"],
        "text": cleaned,
        "removed_artifacts": removed
    }
