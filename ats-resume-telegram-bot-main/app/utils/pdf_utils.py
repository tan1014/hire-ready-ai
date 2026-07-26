import os
from typing import List, Tuple
from PIL import Image
import pdfplumber
import logging

logger = logging.getLogger(__name__)


def convert_pdf_to_images(pdf_path: str, dpi: int = 200) -> List[Image.Image]:
    """
    Render each page of a PDF file into a PIL Image.
    Uses pdf2image if available, otherwise falls back to pdfplumber page rendering.
    """
    images = []
    try:
        from pdf2image import convert_from_path
        images = convert_from_path(pdf_path, dpi=dpi)
        logger.info(f"Rendered {len(images)} pages from PDF using pdf2image.")
        return images
    except Exception as e:
        logger.warning(f"pdf2image conversion failed/not installed ({e}). Falling back to pdfplumber rendering.")

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                pil_image = page.to_image(resolution=dpi).original
                images.append(pil_image)
        logger.info(f"Rendered {len(images)} pages from PDF using pdfplumber.")
    except Exception as ex:
        logger.error(f"Failed to convert PDF to images: {ex}")
        raise ValueError(f"Could not convert PDF at {pdf_path} to images.") from ex

    return images


def extract_digital_text_and_boxes(pdf_path: str) -> List[dict]:
    """
    Extract digital text along with bounding boxes per word for LayoutLM processing.
    Returns a list of dicts: [{'text': str, 'bbox': [x0, y0, x1, y1], 'page': int}]
    """
    words_data = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                words = page.extract_words()
                page_width, page_height = page.width, page.height
                for w in words:
                    # Normalize bounding box to 0-1000 range for LayoutLM
                    normalized_bbox = [
                        int(1000 * (w['x0'] / page_width)),
                        int(1000 * (w['top'] / page_height)),
                        int(1000 * (w['x1'] / page_width)),
                        int(1000 * (w['bottom'] / page_height)),
                    ]
                    words_data.append({
                        "text": w["text"],
                        "bbox": normalized_bbox,
                        "page": page_idx
                    })
    except Exception as e:
        logger.error(f"Error extracting word-level bounding boxes: {e}")

    return words_data


def load_document_as_images(file_path: str) -> List[Image.Image]:
    """
    Unified image loader accepting PDFs, PNGs, JPEGs, TIFFs.
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return convert_pdf_to_images(file_path)
    elif ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]:
        image = Image.open(file_path).convert("RGB")
        return [image]
    else:
        raise ValueError(f"Unsupported file format: {ext}")
