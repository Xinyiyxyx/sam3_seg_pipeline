"""All SAM3 text prompts in one place.

Prompt-writing lesson learned on the grinding data: describe the VISUAL
APPEARANCE in the image, not the semantic category. "weld protrusion"
(semantics) finds nothing on IR frames; "bright seam line" (appearance) works.
"""

# Plate localization (only needed when no fixed crop box is given).
PLATE_PROMPT = "the small metal workpiece plate held by the clamp"

# Weld seam on color images: the bead reads as a raised metallic ridge.
COLOR_WELD_PROMPT = "the raised metallic weld protrusion on the steel plate"

# Weld seam on infrared (IR) images: the bead reads as a bright band.
IR_WELD_PROMPT = "the bright weld seam line"
