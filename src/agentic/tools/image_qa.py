"""Image QA tool — deterministic offline image analysis + optional caption/VQA.

Input format: ``<image_path>`` or ``<image_path> | <question>``. Offline it reports
verifiable facts (format, size, mode, brightness, dominant channel). With a
vision-language model available (transformers BLIP) and ``AGENTIC_IMAGE_QA=auto`` it
also produces a caption / answers the question.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from .base import Tool


def _parse(inp: str) -> tuple[str, str]:
    if "|" in inp:
        path, question = inp.split("|", 1)
        return path.strip(), question.strip()
    return inp.strip(), ""


@lru_cache(maxsize=1)
def _blip():
    try:
        from transformers import BlipForConditionalGeneration, BlipProcessor

        proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        return proc, model
    except Exception:
        return None


class ImageQA:
    def __init__(self, config) -> None:
        self.mode = config.image_qa_mode  # auto | off

    def run(self, inp: str) -> str:
        if self.mode == "off":
            return "Image QA is disabled by configuration."
        path, question = _parse(inp)
        if not path or not Path(path).exists():
            return f"Image not found: '{path}'. Provide a valid image path."
        try:
            from PIL import Image

            img = Image.open(path).convert("RGB")
        except Exception as exc:
            return f"Could not open image ({exc}). Install pillow for image analysis."

        w, h = img.size
        pixels = list(img.getdata())
        n = len(pixels) or 1
        r = sum(p[0] for p in pixels) / n
        g = sum(p[1] for p in pixels) / n
        b = sum(p[2] for p in pixels) / n
        brightness = (r + g + b) / 3
        dominant = max((("red", r), ("green", g), ("blue", b)), key=lambda x: x[1])[0]
        facts = (
            f"Image '{Path(path).name}': {w}x{h}px, aspect {w / h:.2f}, "
            f"mean brightness {brightness:.0f}/255, dominant channel {dominant} "
            f"(R{r:.0f} G{g:.0f} B{b:.0f})."
        )

        caption = ""
        # Captioning downloads a vision model — opt-in via AGENTIC_IMAGE_CAPTION=1 so
        # the default stays fast + offline (facts only).
        if self.mode == "auto" and os.getenv("AGENTIC_IMAGE_CAPTION", "").lower() in {
            "1",
            "true",
            "yes",
        }:
            blip = _blip()
            if blip is not None:
                try:
                    proc, model = blip
                    inputs = proc(img, question or None, return_tensors="pt")
                    out = model.generate(**inputs, max_new_tokens=40)
                    caption = proc.decode(out[0], skip_special_tokens=True)
                except Exception:
                    caption = ""
        if caption:
            return f"{facts}\nVisual description: {caption}"
        if question:
            return (
                f"{facts}\n(Full visual Q&A needs a vision model; reporting measurable facts only.)"
            )
        return facts


def make_image_qa_tool(config) -> Tool:
    return Tool(
        name="image_qa",
        description="Analyze an image (format/size/brightness) and, if available, caption it. "
        "Input: '<image_path>' or '<image_path> | <question>'.",
        fn=ImageQA(config).run,
    )
