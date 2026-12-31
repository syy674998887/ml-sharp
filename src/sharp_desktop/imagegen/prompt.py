"""Settings for one image extension and the prompt built from them."""

from __future__ import annotations

from dataclasses import dataclass

EDGES = ("top", "right", "bottom", "left")
ASPECTS = frozenset({"keep", "16:9", "4:3", "1:1", "9:16"})
PADDING_RANGE = (1, 50)
VARIANT_RANGE = (1, 8)

# Shortcuts accepted besides a comma-separated list of edges.
EDGE_GROUPS = {
    "all": EDGES,
    "horizontal": ("right", "left"),
    "vertical": ("top", "bottom"),
}


@dataclass(frozen=True)
class ExtensionSettings:
    """What the user asked for."""

    edges: tuple[str, ...] = EDGES
    aspect: str = "keep"
    guard_band_enabled: bool = True
    padding_percent: int = 15
    preserve_original_details: bool = True
    user_prompt: str = ""


def parse_edges(value: str) -> tuple[str, ...]:
    """Parse the edges to extend, e.g. `all` or `top,left`."""
    value = value.strip() or "all"
    if value in EDGE_GROUPS:
        return EDGE_GROUPS[value]
    requested = {item.strip() for item in value.split(",") if item.strip()}
    if not requested or not requested <= set(EDGES):
        raise ValueError("Invalid extension direction.")
    return tuple(edge for edge in EDGES if edge in requested)


def build_prompt(settings: ExtensionSettings, variants: int) -> str:
    """Build the Codex imagegen prompt for a number of candidate images."""
    where = _describe_edges(settings.edges)
    if settings.guard_band_enabled:
        extension = (
            f"Extend the image outward on {where} by approximately {settings.padding_percent}%."
        )
    else:
        extension = (
            f"Extend the image outward on {where}. "
            "Follow the user direction for how much new image area to add; "
            "if no amount is specified, choose a natural expansion amount."
        )

    task = [extension]
    if settings.preserve_original_details:
        task.append(
            "Use the original image as the visual anchor; "
            "avoid unnecessary changes to the existing image area."
        )
    task.append(
        "Keep the result visually coherent with the scene, style, lighting, perspective, "
        "materials, and background."
    )
    if settings.aspect == "keep":
        task.append("Keep the natural expanded aspect ratio; do not force a specific target ratio.")
    else:
        task.append(
            f"After extending outward, keep the final composition close to {settings.aspect} "
            "without cropping the original image content."
        )
    task.append(
        "Avoid adding text, logos, watermarks, borders, or frames unless explicitly requested."
    )

    user_prompt = settings.user_prompt.strip()
    output = [
        "Generate exactly one final candidate image."
        if variants == 1
        else f"Generate exactly {variants} distinct candidate images.",
        "If image generation fails, return the failure message.",
        "After image generation finishes, stop.",
    ]
    return "\n".join(
        [
            "Use $imagegen to edit the attached image.",
            "",
            "Task:",
            *(f"- {line}" for line in task),
            *(["", "User direction:", user_prompt, ""] if user_prompt else [""]),
            "Output:",
            *(f"- {line}" for line in output),
            "",
        ]
    )


def _describe_edges(edges: tuple[str, ...]) -> str:
    selected = [edge for edge in EDGES if edge in edges]
    if len(selected) == len(EDGES):
        return "all four sides"
    if selected == ["right", "left"]:
        return "the left and right edges only"
    if selected == ["top", "bottom"]:
        return "the top and bottom edges only"
    labels = [f"{edge} edge" for edge in selected]
    if len(labels) == 1:
        return f"the {labels[0]} only"
    if len(labels) == 2:
        return f"the {labels[0]} and {labels[1]} only"
    return "the " + ", ".join(labels[:-1]) + f", and {labels[-1]} only"
