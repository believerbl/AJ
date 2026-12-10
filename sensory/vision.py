import base64
import io
import logging
import re
from pathlib import Path
from typing import List, Optional

import pyautogui
from PIL import Image

import config

logger = logging.getLogger(__name__)

# Trigger words indicating the user explicitly wants AJ to inspect their live screen
SCREEN_INTENT_RE = re.compile(
    r"\b(screen|screenshot|window|looking at|what is on my|see my desktop|on display)\b",
    re.IGNORECASE,
)


def should_capture_screen(user_input: str, explicit_capture: Optional[bool] = None) -> bool:
    """
    Demand-driven vision check: avoids taking screenshots on every turn unless
    explicitly requested by the caller or clearly implied by the user prompt.
    """
    if explicit_capture is not None:
        return bool(explicit_capture)
    if config.VISION_ENABLED_BY_DEFAULT:
        return True
    return bool(SCREEN_INTENT_RE.search(user_input or ""))


class VisionPipeline:
    """
    Handles capturing desktop screenshots and encoding arbitrary image files
    (e.g., photos, scanned docs, screenshots) for multimodal LLM contexts.
    """

    def __init__(self):
        pyautogui.FAILSAFE = False

    def capture_screen(self) -> Optional[Image.Image]:
        """Capture the main screen."""
        try:
            return pyautogui.screenshot()
        except Exception as e:
            logger.error(f"Failed to capture screenshot: {e}")
            return None

    def process_image_for_llm(self, image: Optional[Image.Image]) -> str:
        """Resize, compress, and encode a PIL image as a JPEG base64 data URI."""
        if not image:
            return ""

        try:
            working = image.copy()
            new_size = (
                max(1, int(working.width * config.SCREENSHOT_RESIZE_FACTOR)),
                max(1, int(working.height * config.SCREENSHOT_RESIZE_FACTOR)),
            )

            if new_size[0] > config.SCREENSHOT_MAX_SIZE[0] or new_size[1] > config.SCREENSHOT_MAX_SIZE[1]:
                working.thumbnail(config.SCREENSHOT_MAX_SIZE, Image.Resampling.LANCZOS)
            else:
                working = working.resize(new_size, Image.Resampling.LANCZOS)

            if working.mode != "RGB":
                working = working.convert("RGB")

            buffered = io.BytesIO()
            working.save(buffered, format="JPEG", quality=70)
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{img_str}"
        except Exception as e:
            logger.error(f"Failed to process image: {e}")
            return ""

    def encode_image_file(self, path_or_uri: str) -> str:
        """
        Load an arbitrary local image file and return a compressed JPEG data URI,
        or pass through an existing data:image/... URI.
        """
        if not path_or_uri:
            return ""
        if path_or_uri.startswith("data:image/"):
            return path_or_uri

        img_path = Path(path_or_uri)
        if not img_path.exists() or not img_path.is_file():
            logger.warning(f"[VisionPipeline] Image file not found: {path_or_uri}")
            return ""

        try:
            with Image.open(img_path) as img:
                return self.process_image_for_llm(img)
        except Exception as exc:
            logger.error(f"[VisionPipeline] Failed to open image '{path_or_uri}': {exc}")
            return ""

    def collect_images(
        self,
        *,
        user_input: str = "",
        capture_screen: Optional[bool] = None,
        image_paths: Optional[List[str]] = None,
    ) -> List[str]:
        """Collect compressed image data URIs on demand + any explicit host image inputs."""
        images: List[str] = []

        if should_capture_screen(user_input, explicit_capture=capture_screen):
            screen_uri = self.get_vision_context()
            if screen_uri:
                images.append(screen_uri)

        for item in image_paths or []:
            encoded = self.encode_image_file(item)
            if encoded:
                images.append(encoded)

        return images

    def get_vision_context(self) -> str:
        """Capture and encode the current screen context."""
        img = self.capture_screen()
        if img:
            return self.process_image_for_llm(img)
        return ""
