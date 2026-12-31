from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import fitz
import numpy as np
from PIL import Image, ImageOps
from rapidfuzz import fuzz

from src.llm import LLMError


# A heading is a line made only of these words, with at least one from the first group.
_TOPICS = (
    "experience|employment|history|background|education|qualifications?|skills?|projects?|certifications?|certificates?|"
    "licen[cs]es?|languages?|summary|profile|objective|about|contact|awards?|honou?rs?|achievements?|publications?|talks?|"
    "picture|interests?|hobbies|activities|volunteering|community|references?|courses?|training|strengths|expertise|leadership|competenc(?:ies|e)"
)
_EXTRAS = (
    "work|professional|career|academic|technical|key|core|selected|personal|relevant|other|additional|volunteer|"
    "research|tools|and|&|me|of|my"
)
HEADING = re.compile(rf"(?=.*(?:{_TOPICS}))(?:{_TOPICS}|{_EXTRAS})+:?")


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


@dataclass(frozen=True)
class Page:
    number: int
    text: str
    method: str  # "text", "ocr" or "vlm"
    unsure: tuple[str, ...] = ()  # numbers the vision model read in an image and OCR did not
    unread: tuple[str, ...] = ()  # numbers OCR read there and the vision model did not


class LoadError(Exception):
    pass


_OCR_ENGINE = None
_SPACES = {9, 10, 13, 32, 160}
READER = 5  # raise it when the text read from a file changes, so that saved pages are read again
# In font heights. LaTeX writes no space characters: its words are about 0.28 apart, 0.2 in a tight
# line. The letters of a spaced-out heading are about 0.1 apart.
_WORD_GAP = 0.17


def ocr_boxes(image: Image.Image) -> list[Box]:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr import RapidOCR

        _OCR_ENGINE = RapidOCR(params={"Global.log_level": "error"})

    # RapidOCR expects BGR arrays.
    bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
    result = _OCR_ENGINE(bgr)
    if result is None or result.boxes is None or result.txts is None:
        return []

    boxes = []
    for points, text in zip(result.boxes, result.txts):
        if not text or not str(text).strip():
            continue
        pts = np.asarray(points, dtype=float)
        boxes.append(
            Box(
                float(pts[:, 0].min()),
                float(pts[:, 1].min()),
                float(pts[:, 0].max()),
                float(pts[:, 1].max()),
                str(text).strip(),
            )
        )
    return boxes


def _same_row(a: Box, b: Box) -> bool:
    min_height = min(a.y1 - a.y0, b.y1 - b.y0)
    if min_height <= 0:
        return False
    overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
    return overlap > 0.5 * min_height


def _sort_rows(boxes: list[Box]) -> list[Box]:
    rows: list[list[Box]] = []
    for box in sorted(boxes, key=lambda b: (b.y0, b.x0)):
        for row in rows:
            if _same_row(box, row[0]):
                row.append(box)
                break
        else:
            rows.append([box])

    rows.sort(key=lambda row: min(b.y0 for b in row))
    ordered = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda b: b.x0))
    return ordered


def _gaps(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(intervals) < 2:
        return []
    spans = sorted(intervals)
    current_end = spans[0][1]
    gaps = []
    for start, end in spans[1:]:
        if start > current_end:
            gaps.append((current_end, start))
        current_end = max(current_end, end)
    return gaps


def _widest_gap(intervals: list[tuple[float, float]]) -> tuple[float, float] | None:
    gaps = _gaps(intervals)
    if not gaps:
        return None
    return max(gaps, key=lambda gap: gap[1] - gap[0])


def strip_accents(text: str) -> str:
    """Drop accents and curly apostrophes, keep letter case."""
    decomposed = unicodedata.normalize("NFKD", text.replace("\u2019", "'"))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def heading_name(line: str) -> str:
    """The section name if the line is a heading. PDF text can say "Educati on", so spaces are ignored."""
    squeezed = "".join(strip_accents(line).lower().split())
    if len(squeezed) > 50 or not HEADING.fullmatch(squeezed):
        return ""
    return " ".join(re.findall(f"{_TOPICS}|{_EXTRAS}", squeezed))


def _x_extent(boxes: list[Box]) -> float:
    return max(b.x1 for b in boxes) - min(b.x0 for b in boxes)


def _is_sidebar(side: list[Box], main: list[Box]) -> bool:
    """A narrow column with text under its own headings, such as Skills. Dates and cities on the right
    have no heading, and labels in the margin stand on the rows they belong to."""
    texts = [box.text for box in side]
    plain = [text for text in texts if not heading_name(text) and not re.search(r"\d", text)]
    on_a_row = sum(
        any(abs(a.y0 + a.y1 - b.y0 - b.y1) < 0.2 * (a.y1 - a.y0) for b in main) for a in side
    )
    return any(map(heading_name, texts)) and len(plain) >= 3 and on_a_row < len(side) / 2


def _vertical_split(
    boxes: list[Box], region_width: float
) -> tuple[list[Box], list[Box], float, float] | None:
    gaps = sorted(_gaps([(b.x0, b.x1) for b in boxes]), key=lambda gap: gap[0] - gap[1])
    for rank, gap in enumerate(gaps):
        split = (gap[0] + gap[1]) / 2
        left = [b for b in boxes if b.x1 <= split]
        right = [b for b in boxes if b.x0 >= split]
        if len(left) < 3 or len(right) < 3:
            continue
        left_width, right_width = _x_extent(left), _x_extent(right)
        side, main = (left, right) if left_width < right_width else (right, left)
        if all(re.search(r"\b(19|20)\d\d\b", box.text) for box in side):
            continue  # only dates, which belong to the rows beside them
        narrow = min(left_width, right_width) < 0.2 * region_width
        if _is_sidebar(side, main) if narrow else rank == 0:
            return left, right, left_width, right_width
    return None


def _order(boxes: list[Box], region_width: float) -> list[Box]:
    if len(boxes) <= 1:
        return boxes

    vertical = _vertical_split(boxes, region_width)
    if vertical is not None:
        left, right, left_width, right_width = vertical
        return _order(left, left_width) + _order(right, right_width)

    for horizontal_gap in _gaps([(b.y0, b.y1) for b in boxes]):
        split = (horizontal_gap[0] + horizontal_gap[1]) / 2
        top = [b for b in boxes if b.y1 <= split]
        bottom = [b for b in boxes if b.y0 >= split]
        if (
            len(top) + len(bottom) == len(boxes)
            and top
            and bottom
            and _vertical_split(bottom, region_width) is not None
        ):
            return _order(top, region_width) + _order(bottom, region_width)

    horizontal_gap = _widest_gap([(b.y0, b.y1) for b in boxes])
    if horizontal_gap is not None:
        split = (horizontal_gap[0] + horizontal_gap[1]) / 2
        top = [b for b in boxes if b.y1 <= split]
        bottom = [b for b in boxes if b.y0 >= split]
        if len(top) + len(bottom) == len(boxes) and top and bottom:
            return _order(top, region_width) + _order(bottom, region_width)

    return _sort_rows(boxes)


def order_boxes(boxes: list[Box], page_width: float) -> list[Box]:
    if not boxes:
        return []
    return _order(list(boxes), float(page_width))


def _boxes_to_text(boxes: list[Box]) -> str:
    lines: list[list[Box]] = []
    for box in boxes:
        if lines and _same_row(box, lines[-1][0]):
            lines[-1].append(box)
        else:
            lines.append([box])

    rendered = []
    for line in lines:
        parts = [b.text.strip() for b in sorted(line, key=lambda b: b.x0) if b.text.strip()]
        if parts:
            rendered.append(" ".join(parts))
    return "\n".join(rendered)


def _pdf_line_boxes(page: fitz.Page) -> list[Box]:
    chars = []
    for span in page.get_texttrace():
        if span.get("type") == 3:
            continue
        span_chars = list(span.get("chars", ()))
        # Trailing padding can overlap the next column; keep one space for a following span.
        while len(span_chars) > 1 and all(c[0] in _SPACES for c in span_chars[-2:]):
            span_chars.pop()
        for codepoint, _glyph, _origin, bbox in span_chars:
            if codepoint <= 0 or codepoint > 0x10FFFF:
                continue
            char = chr(codepoint)
            if char in "\r\n\t":
                char = " "
            if char == "\ufffd" or "\ue000" <= char <= "\uf8ff":
                continue  # an icon, or a letter the file does not name
            if char == "\xad":
                char = "-"  # printed on the page, so not a hidden one
            if "\ufb00" <= char <= "\ufb06":
                char = unicodedata.normalize("NFKC", char)  # one sign for "fi", which no search would match
            x0, y0, x1, y1 = (float(v) for v in bbox)
            chars.append((x0, y0, x1, y1, char))

    if not chars:
        return []

    chars.sort(key=lambda c: (c[1], c[0]))
    raw_lines: list[list] = []
    for x0, y0, x1, y1, char in chars:
        height = y1 - y0
        for line in raw_lines:
            line_height = line[3] - line[1]
            min_height = min(height, line_height)
            overlap = min(y1, line[3]) - max(y0, line[1])
            if min_height > 0 and overlap > 0.5 * min_height:
                line[0] = min(line[0], x0)
                line[1] = min(line[1], y0)
                line[2] = max(line[2], x1)
                line[3] = max(line[3], y1)
                line[4].append((x0, y0, x1, y1, char))
                break
        else:
            raw_lines.append([x0, y0, x1, y1, [(x0, y0, x1, y1, char)]])

    boxes = []
    for _lx0, _ly0, _lx1, _ly1, items in raw_lines:
        segments: list[list[tuple[float, float, float, float, str]]] = []
        current: list[tuple[float, float, float, float, str]] = []
        prev_x1 = None
        prev_height = None
        for item in sorted(items, key=lambda c: c[0]):
            cx0, cy0, cx1, cy1, char = item
            height = cy1 - cy0
            if not char.isspace():
                if (
                    prev_x1 is not None
                    and cx0 - prev_x1 > 1.5 * min(height, prev_height or height)
                ):
                    segments.append(current)
                    current = []
                # The second half of a joined "fi" has no width and starts where the first half does.
                prev_x1 = max(prev_x1 or cx1, cx1)
                prev_height = height
            current.append(item)
        if current:
            segments.append(current)

        for segment in segments:
            text = ""
            prev_x1 = None
            prev_height = None
            for cx0, _cy0, cx1, _cy1, char in segment:
                height = _cy1 - _cy0
                if (
                    prev_x1 is not None
                    and not char.isspace()
                    and text
                    and not text[-1].isspace()
                    and cx0 - prev_x1 > _WORD_GAP * min(height, prev_height or height)
                ):
                    text += " "
                text += char
                prev_x1 = max(prev_x1 or cx1, cx1)
                prev_height = height
            text = " ".join(text.split())
            if text:
                boxes.append(
                    Box(
                        min(c[0] for c in segment),
                        min(c[1] for c in segment),
                        max(c[2] for c in segment),
                        max(c[3] for c in segment),
                        text,
                    )
                )
    return boxes


def _visible_char_count(boxes: list[Box]) -> int:
    return sum(1 for box in boxes for char in box.text if not char.isspace())


def _numbers(text: str) -> dict[str, tuple[str, int]]:
    """Digits of each number -> (as printed, how often). Spaces inside a phone number do not matter."""
    found: dict[str, tuple[str, int]] = {}
    for match in re.finditer(r"\d(?:[ .,/()]*\d)*", text):
        digits = re.sub(r"\D", "", match.group())
        found[digits] = found.get(digits, (match.group(), 0))[0], found.get(digits, ("", 0))[1] + 1
    return found


def number_doubts(text: str, other: str) -> list[str]:
    """Numbers in `text` that a second reading of the same image does not confirm.

    shortcut: skips single digits, which OCR often makes out of bullets; revisit if they matter.
    """
    ours, theirs = _numbers(text), _numbers(other)
    unmatched = [digits for digits, (_, count) in theirs.items() if count > ours.get(digits, ("", 0))[1]]
    return [
        printed for digits, (printed, count) in ours.items()
        if len(digits) > 1 and count > theirs.get(digits, ("", 0))[1]
        and not any(digits in longer for longer in unmatched)  # one reader joined two numbers
    ]


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]{3,}", text)


ReadImage = Callable[[Image.Image], str]


def _letters(text: str) -> str:
    return re.sub(r"[\W_]", "", strip_accents(text))


def _find_box(line: str, boxes: list[tuple[Box, str]]) -> int | None:
    """The first box that holds the line, or else one that shares its beginning: either can hold more than the other."""
    whole = [fuzz.ratio(line, letters) for _, letters in boxes]
    if whole and max(whole) >= 85:
        return whole.index(max(whole))
    size = [min(len(line), len(letters)) for _, letters in boxes]
    start = [fuzz.ratio(line[:n], letters[:n]) if n >= 4 else 0 for n, (_, letters) in zip(size, boxes)]
    return start.index(max(start)) if start and max(start) >= 85 else None


def on_rows(text: str, boxes: list[Box], width: float) -> str:
    """The vision model's lines in the order of the page. It tends to move the dates at the right edge
    below the job they belong to, while OCR knows the place of every line."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    free = [(box, _letters(box.text)) for box in order_boxes(boxes, width) if _letters(box.text)]
    placed: list[Box] = []
    unseen = 0
    for line in lines:
        rest, parts = _letters(line), []
        while rest and (at := _find_box(rest, free)) is not None:
            box, letters = free.pop(at)
            parts.append(box)
            if len(letters) > len(rest) + 3:  # the box goes on with another line
                cut = box.x0 + (box.x1 - box.x0) * len(rest) / len(letters)
                parts[-1] = Box(box.x0, box.y0, cut, box.y1, "")
                free.insert(at, (Box(cut, box.y0, box.x1, box.y1, ""), letters[len(rest):]))
            rest = rest[len(letters):]
        if parts:
            first = parts[0]
            placed.append(Box(min(b.x0 for b in parts), first.y0, max(b.x1 for b in parts), first.y1, line))
        else:
            unseen += len(line)
            last = placed[-1] if placed else Box(0, 0, 1, 0, "")
            placed.append(Box(last.x0, last.y1 + 0.1, last.x1, last.y1 + 0.2, line))
    if unseen > 0.3 * sum(map(len, lines)):
        return text
    return _boxes_to_text(order_boxes(placed, width))


def _page_boxes(image: Image.Image, whole_page: bool) -> list[Box]:
    boxes = ocr_boxes(image)
    if boxes or not whole_page:
        return boxes
    # OCR can overlook a single short line on an empty page, but not on half of it.
    middle = image.height // 2
    upper, lower = (ocr_boxes(image.crop((0, top, image.width, end))) for top, end in ((0, middle), (middle, image.height)))
    return upper + [Box(b.x0, b.y0 + middle, b.x1, b.y1 + middle, b.text) for b in lower]


def _read_image(image: Image.Image, read_image: ReadImage | None, number: int, whole_page: bool = True) -> Page:
    """The vision model reads better, above all accents, but its mistakes look right. So OCR checks its numbers."""
    boxes = _page_boxes(image, whole_page)
    ocr = _boxes_to_text(order_boxes(boxes, float(image.width)))
    if read_image and (whole_page or _words(ocr)):  # most pictures inside a page are photos and logos
        try:
            text = read_image(image)
        except LLMError as exc:
            print(f"  warning: the vision model could not read an image, OCR is used: {exc}", file=sys.stderr)
            text = ""
        if text and len(text.split()) >= len(ocr.split()) / 2:
            text = on_rows(text, boxes, float(image.width))
            return Page(number, text, "vlm", tuple(number_doubts(text, ocr)), tuple(number_doubts(ocr, text)))
    return Page(number, ocr, "ocr")


def _pictures(page: fitz.Page, boxes: list[Box]) -> list[Image.Image]:
    """Pictures large enough to hold text, without backgrounds that the page's own text lies on."""
    found = []
    for info in page.get_image_info():
        area = fitz.Rect(info["bbox"]) & page.rect
        if area.width < 60 or area.height < 30:
            continue
        if any(area.contains(fitz.Point((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)) for b in boxes):
            continue
        pix = page.get_pixmap(dpi=200, clip=area, colorspace=fitz.csRGB, alpha=False)
        found.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    return found


def _add_pictures(page: Page, pictures: list[Image.Image], read_image: ReadImage | None) -> Page:
    for picture in pictures:
        read = _read_image(picture, read_image, page.number, whole_page=False)
        if len(_words(read.text)) < 2:
            continue
        page = Page(
            page.number, f"{page.text}\n\nPicture:\n{read.text}", page.method,
            page.unsure + read.unsure, page.unread + read.unread,
        )
    return page


def _load_pdf(path: Path, read_image: ReadImage | None = None) -> tuple[list[Page], bool]:
    """The pages, and whether any of them needed an image to be read."""
    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise LoadError(f"{path}: cannot open PDF") from exc

    try:
        if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
            raise LoadError(f"{path}: encrypted PDF")
        if doc.page_count == 0:
            raise LoadError(f"{path}: PDF has no pages")

        pages, images = [], False
        for index in range(doc.page_count):
            page = doc.load_page(index)
            boxes = _pdf_line_boxes(page)
            if _visible_char_count(boxes) >= 50:
                text = _boxes_to_text(order_boxes(boxes, float(page.cropbox.width)))
                pictures = _pictures(page, boxes)
                images = images or bool(pictures)
                pages.append(_add_pictures(Page(index + 1, text, "text"), pictures, read_image))
            else:
                pix = page.get_pixmap(dpi=200, colorspace=fitz.csRGB, alpha=False)
                image = Image.frombytes(
                    "RGB", (pix.width, pix.height), pix.samples
                )
                images = True
                read = _read_image(image, read_image, index + 1)
                own = _boxes_to_text(order_boxes(boxes, float(page.cropbox.width)))
                if own and len(read.text.split()) <= len(own.split()):  # a short last page, not a scan
                    read = Page(index + 1, own, "text")
                pages.append(read)
        return pages, images
    except LoadError:
        raise
    except Exception as exc:
        raise LoadError(f"{path}: failed to read PDF") from exc
    finally:
        doc.close()


def _load_image(path: Path, read_image: ReadImage | None = None) -> list[Page]:
    try:
        with Image.open(path) as image:
            image.load()
            image = ImageOps.exif_transpose(image)
            rgb = image.convert("RGB")
    except Exception as exc:
        raise LoadError(f"{path}: cannot read image") from exc

    try:
        return [_read_image(rgb, read_image, 1)]
    except Exception as exc:
        raise LoadError(f"{path}: OCR failed") from exc


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_cache(cache_path: Path, vision: bool | None = None) -> list[Page] | None:
    """Saved pages. `vision` asks for images read with (True) or without (False) the vision model."""
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if data.get("reader") != READER:
            return None
        if None not in (vision, data["vision"]) and vision != data["vision"]:
            return None
        raw_pages = data["pages"]
        if not isinstance(raw_pages, list):
            return None
        pages = []
        for item in raw_pages:
            number = item["number"]
            text = item["text"]
            method = item["method"]
            if (
                not isinstance(number, int)
                or not isinstance(text, str)
                or method not in ("text", "ocr", "vlm")
            ):
                return None
            pages.append(Page(number, text, method, tuple(item["unsure"]), tuple(item["unread"])))
        return pages
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def _write_cache(cache_path: Path, pages: list[Page], vision: bool | None) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reader": READER,
        "vision": vision,  # null: the file has no images to read
        "pages": [asdict(page) for page in pages],
    }
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    fd, temp_name = tempfile.mkstemp(
        dir=cache_path.parent, prefix=cache_path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
        os.replace(temp_name, cache_path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def cached_pages(store: Path, digest: str) -> list[Page] | None:
    return _read_cache(store / "pages" / f"{digest}.json")


def load_document(path: Path, store: Path, read_image: ReadImage | None = None) -> list[Page]:
    path = Path(path)
    store = Path(store)
    try:
        if path.stat().st_size == 0:
            raise LoadError(f"{path}: empty file")
    except OSError as exc:
        raise LoadError(f"{path}: cannot read file") from exc

    try:
        digest = file_sha256(path)
    except OSError as exc:
        raise LoadError(f"{path}: cannot read file") from exc
    cache_path = store / "pages" / f"{digest}.json"
    cached = _read_cache(cache_path, vision=read_image is not None)
    if cached is not None:
        return cached

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages, images = _load_pdf(path, read_image)
    elif suffix in (".jpg", ".jpeg", ".png"):
        pages, images = _load_image(path, read_image), True
    else:
        raise LoadError(f"{path}: unsupported file type")

    _write_cache(cache_path, pages, vision=read_image is not None if images else None)
    return pages


def list_resumes(folder: Path) -> dict[str, Path]:
    folder = Path(folder)
    found = []
    for entry in folder.iterdir():
        if entry.is_file() and entry.suffix.lower() in (".pdf", ".jpg", ".jpeg", ".png"):
            found.append(entry)

    by_stem: dict[str, list[Path]] = {}
    for path in found:
        by_stem.setdefault(path.stem.lower(), []).append(path)

    resumes = {}
    for stem_key, paths in by_stem.items():
        for path in paths:
            if len(paths) > 1:
                resume_id = f"{path.stem}_{path.suffix[1:].lower()}"
            else:
                resume_id = path.stem
            resumes[resume_id] = path
    return {key: resumes[key] for key in sorted(resumes)}
