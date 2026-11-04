import logging
import re
import statistics
from collections import defaultdict

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

# Share of the page height treated as header / footer margin
MARGIN_RATIO = 0.07

# Spelled-out article numbers ("ARTICLE ONE")
NUMBER_WORDS = [
    "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN",
    "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN", "SEVENTEEN",
    "EIGHTEEN", "NINETEEN", "TWENTY",
]
NUMBER_WORD_PATTERN = "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))

# Top-level clause headings, as (kind, pattern). Sub-clauses like "1.1" never
# match because the number must be followed by an optional dot and whitespace.
HEADING_PATTERNS = [
    ("number", re.compile(r"^(\d+)\.?\s+[A-Z]")),
    ("clause", re.compile(r"^Clause\s+(\d+)\b", re.IGNORECASE)),
    (
        "article",
        re.compile(r"^ARTICLE\s*[-–:]?\s*([IVXLC]+|\d+|%s)\b" % NUMBER_WORD_PATTERN, re.IGNORECASE),
    ),
    ("section", re.compile(r"^Section\s+(\d+)(?:\.(?!\d))?\s+\S", re.IGNORECASE)),
    ("roman", re.compile(r"^([IVX]+)\.\s+[A-Z]")),
    # Whole label kept ("SCHEDULE 1") so it is not confused with clause 1
    # The identifier must be a number or a single letter, so a sentence like
    # "Schedule shall constitute..." is not a heading
    (
        "schedule",
        re.compile(r"^((?:SCHEDULE|Schedule|ANNEX|Annex|APPENDIX|Appendix)\s+(?:\d+(?:\.\d+)*|[A-Z]|[IVX]+)\b)"),
    ),
]

# Sub-clause at the start of a line: "3.1 The Client ..." or "Section 3.1 ..."
SUB_CLAUSE_PATTERN = re.compile(r"^(?:Section\s+)?(\d+)\.(\d+)\.?\s+", re.IGNORECASE)

# Plain-text contracts often run several clauses into one line
# ("... origin. 4. Specific order: ..."), so lines are also split before a
# clause or sub-clause number that follows a sentence end or a wide gap.
# Upper-case ARTICLE only, so a reference like "under Article V" is not split.
# A caps title directly followed by "Section 1.01" ("DEFINITIONS Section 1.01")
# is split too.
INLINE_BREAK_PATTERN = re.compile(
    r"(?<=[A-Z]{2})\s+(?=Section\s+\d+\.\d+)|"
    r"(?:(?<=[.:;])\s+|\s{3,})"
    r"(?=(?:Section\s+)?\d{1,2}(?:\.\d{1,2})?\.?\s+[A-Z(]|ARTICLE\s*[-–:]?\s*(?:\d+|[IVXLC]+|%s)\b)"
    % NUMBER_WORD_PATTERN
)

# Clause label at the start of a heading, removed before the TOC check
TOC_LABEL_PATTERN = re.compile(
    r"^(?:ARTICLE\s*[-–:]?\s*\w+|Section\s+\d+\.?|Clause\s+\d+|\d+\.?|[IVX]+\.)\s*", re.IGNORECASE
)

# Below this much text per heading, a run of headings is a table of contents
MAX_TOC_CHARS_PER_HEADING = 500

# A heading line longer than this also carries body text
MAX_HEADING_LENGTH = 80

ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


# -------------------------------
# Text Cleaning
# -------------------------------


def clean_text(text):
    """
    Normalises whitespace in extracted PDF text.
    """

    text = text.replace(" ", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def join_segments(segments):
    """
    Joins (text, start) line segments into one string.

    Lines are joined with a space so the last word of one line does not run
    into the first word of the next ("Supplier" + "shall"). A line ending in a
    hyphenated word rejoins its continuation without a space ("Agree-" + "ment").

    When every start is known (plain-text input), also returns `origin`: for
    each output character, its offset in the source text. Otherwise None.
    """

    chars = []
    origin = []

    for text, start in segments:

        stripped = text.strip()

        if not stripped:
            continue

        if start is not None:
            start += len(text) - len(text.lstrip())

        text = stripped

        if len(chars) >= 2 and chars[-1] == "-" and chars[-2].isalpha():
            chars.pop()
            origin.pop()
        elif chars:
            chars.append(" ")
            origin.append(start)

        for i, char in enumerate(text):

            if char.isspace():
                if chars[-1:] == [" "]:
                    continue
                char = " "

            chars.append(char)
            origin.append(None if start is None else start + i)

    has_origin = bool(origin) and all(o is not None for o in origin)

    return "".join(chars), origin if has_origin else None


def join_lines(lines):

    return join_segments([(line, None) for line in lines])[0]


# -------------------------------
# Extract lines with metadata
# -------------------------------


def extract_pdf_lines(pdf_bytes):
    """
    Takes PDF bytes and returns one record per text line.

    Output:
    [
        {
            page: 1,
            text: "...",
            font_size: 10.0,
            bold: True,          # True when most of the line is bold
            x0: 72.0,            # left edge of the line
            y0: 76.0,            # top of the line
            y1: 88.0,            # bottom of the line
            page_height: 841.9
        }
    ]
    """

    document = fitz.open(stream=pdf_bytes, filetype="pdf")

    lines = []

    for page_number, page in enumerate(document):

        page_height = page.rect.height
        page_dict = page.get_text("dict")
        page_lines = []

        for block in page_dict["blocks"]:

            # Ignore images
            if "lines" not in block:
                continue

            for line in block["lines"]:

                line_text = ""
                max_font_size = 0
                total_chars = 0
                bold_chars = 0

                for span in line["spans"]:

                    span_text = span["text"]
                    line_text += span_text
                    max_font_size = max(max_font_size, span["size"])

                    char_count = len(span_text.strip())
                    total_chars += char_count

                    # Flag 16 = bold in PyMuPDF; some fonts only say so in the name
                    if span["flags"] & 16 or "bold" in span["font"].lower():
                        bold_chars += char_count

                line_text = clean_text(line_text)

                if not line_text:
                    continue

                page_lines.append(
                    {
                        "page": page_number + 1,
                        "text": line_text,
                        "font_size": round(max_font_size, 1),
                        "x0": line["bbox"][0],
                        "y0": line["bbox"][1],
                        "y1": line["bbox"][3],
                        "page_height": page_height,
                        "_bold_chars": bold_chars,
                        "_total_chars": total_chars,
                    }
                )

        lines.extend(merge_rows(page_lines))

    document.close()

    for line in lines:
        total = line.pop("_total_chars")
        bold = line.pop("_bold_chars")
        line["bold"] = (bold / total) > 0.6 if total else False

    return lines


def merge_rows(page_lines):
    """
    Merges pieces of text that sit on the same visual row.

    Some PDFs store "1" and "DEFINITIONS" (or "1.1" and its text) as separate
    lines laid out with a tab stop, which hides headings and sub-clause numbers.
    """

    def center(line):
        return (line["y0"] + line["y1"]) / 2

    page_lines.sort(key=center)

    # Group pieces whose vertical centre falls inside the first piece's box
    groups = []

    for line in page_lines:

        if groups and groups[-1][0]["y0"] <= center(line) <= groups[-1][0]["y1"]:
            groups[-1].append(line)
        else:
            groups.append([line])

    rows = []

    for group in groups:

        group.sort(key=lambda l: l["x0"])

        row = dict(group[0])
        row["text"] = " ".join(l["text"] for l in group)
        row["font_size"] = max(l["font_size"] for l in group)
        row["y0"] = min(l["y0"] for l in group)
        row["y1"] = max(l["y1"] for l in group)
        row["_bold_chars"] = sum(l["_bold_chars"] for l in group)
        row["_total_chars"] = sum(l["_total_chars"] for l in group)

        rows.append(row)

    return rows


def extract_text_lines(text):
    """
    Takes plain contract text (e.g. CUAD) and returns line records shaped like
    the PDF ones, plus `start`: the line's offset in `text`.

    There is no font or position information, so font_size is 0 and every
    line is on page 1. Lines are also split before inline clause numbers.
    """

    lines = []

    for raw in re.finditer(r"[^\n]+", text):

        segment_start = raw.start()
        pieces = INLINE_BREAK_PATTERN.split(raw.group())
        offset = 0

        for piece in pieces:

            # split() drops the separator, so find the piece to keep offsets exact
            offset = raw.group().index(piece, offset)
            stripped = piece.strip()

            if stripped:
                lines.append(
                    {
                        "page": 1,
                        "text": clean_text(stripped),
                        "raw": stripped,
                        "start": segment_start + offset + len(piece) - len(piece.lstrip()),
                        "font_size": 0,
                        "bold": False,
                    }
                )

            offset += len(piece)

    return lines


# -------------------------------
# Remove repeating headers/footers
# -------------------------------


def in_margin(line):

    margin = line["page_height"] * MARGIN_RATIO

    return line["y1"] <= margin or line["y0"] >= line["page_height"] - margin


def mask_digits(text):

    return re.sub(r"\d+", "#", text.lower())


def is_page_number(text):

    # "3", "- 3 -", "Page 3 of 9", and Roman "- ii -" on front-matter pages
    return bool(
        re.fullmatch(r"(page\s*)?-?\s*(#|[ivx]+)\s*-?(\s*(of|/)\s*#)?", mask_digits(text))
    )


def remove_headers_footers(lines):
    """
    Removes running headers and footers.

    Only lines in the top or bottom margin are candidates, so repeated body
    text like "Signature" or "Name:" is kept. Digits are masked before
    comparing, so "Page 1 of 6" and "Page 2 of 6" count as the same text.
    Bare page numbers in the margin are dropped too.
    """

    pages_per_text = defaultdict(set)

    for line in lines:
        if in_margin(line):
            pages_per_text[mask_digits(line["text"])].add(line["page"])

    repeated = {text for text, pages in pages_per_text.items() if len(pages) >= 2}

    cleaned = []

    for line in lines:

        if in_margin(line) and (mask_digits(line["text"]) in repeated or is_page_number(line["text"])):
            continue

        cleaned.append(line)

    return cleaned


def remove_text_noise(lines):
    """
    Plain text has no page margins, so noise is recognised by its content:
    bare page numbers, rules like "-----", EDGAR "Source: ..." lines and short
    repeated exhibit / confidentiality banners.
    """

    counts = defaultdict(int)

    for line in lines:
        counts[mask_digits(line["text"])] += 1

    cleaned = []

    for line in lines:

        text = line["text"]
        masked = mask_digits(text)

        is_rule = re.fullmatch(r"[-_=*.\s]{3,}", text)
        is_source = text.lower().startswith("source:")
        is_banner = (
            counts[masked] >= 3
            and len(text) <= 80
            and re.search(r"exhibit|confidential|page|\[\*+\]", masked)
        )

        if is_page_number(text) or is_rule or is_source or is_banner:
            continue

        cleaned.append(line)

    return cleaned


# -------------------------------
# Detect headings
# -------------------------------


def roman_to_int(text):

    total = 0
    previous = 0

    for char in reversed(text.upper()):

        value = ROMAN_VALUES[char]
        total = total - value if value < previous else total + value
        previous = max(previous, value)

    return total


def match_heading(text):
    """
    Returns (kind, clause_number) if the text looks like a top-level heading.
    ARTICLE and Roman numbers are converted to digits ("ARTICLE II" -> "2").
    """

    for kind, pattern in HEADING_PATTERNS:

        match = pattern.match(text)

        if not match:
            continue

        number = match.group(1)

        if kind == "schedule":
            return kind, number

        if number.upper() in NUMBER_WORDS:
            number = str(NUMBER_WORDS.index(number.upper()) + 1)
        elif not number.isdigit():
            number = str(roman_to_int(number))

        # "2026 The Parties..." or "250 Main Street" are not clause numbers
        if int(number) >= 100:
            return None

        return kind, number

    return None


def heading_number(text):

    match = match_heading(text)

    return match[1] if match else None


def is_toc_entry(text):
    """
    Table of contents lines ("ARTICLE 1 DEFINITIONS ..... 1") look like
    headings but end in a page number.
    """

    # The title after the label must exist, so a bare "ARTICLE 2" is not a TOC line
    title = re.sub(TOC_LABEL_PATTERN, "", text, count=1)

    return (
        len(text) <= MAX_HEADING_LENGTH
        and bool(re.search(r"[A-Za-z]", title))
        and bool(re.search(r"(\.{3,}|\s)\d{1,3}$", title))
    )


def detect_headings(lines, body_font, require_emphasis=True, require_sequence=True):
    """
    Marks top-level clause headings.

    A line is a heading when it matches a heading pattern and
      - (unless require_emphasis is False) is bold or larger than the body font
      - (unless require_sequence is False) continues the numbering: the first
        heading of a kind is 1 or 2, then each is the previous + 1 (or + 2,
        allowing one missing clause). This filters out numbered list items
        like "1. The Company shall..." inside a clause.
    """

    last_number = {}
    # Line indexes of the headings accepted so far, per kind
    accepted = defaultdict(list)

    for index, line in enumerate(lines):

        line["is_heading"] = False
        line["clause_number"] = None
        line["kind"] = None

        match = match_heading(line["text"])

        if match is None or is_toc_entry(line["text"]):
            continue

        kind, number = match
        emphasised = line["font_size"] > body_font or line["bold"]

        if require_emphasis and not emphasised:
            continue

        # Under ARTICLE / Section / Roman headings, "1. ..." lines are list items.
        # Two Roman headings are required, since one stray "I." is often a list item.
        if kind == "number" and (accepted["article"] or accepted["section"] or len(accepted["roman"]) >= 2):
            continue

        if kind == "schedule":
            # Schedules often restart their own numbering
            last_number.pop("number", None)
            accepted.pop("number", None)
        elif require_sequence:
            previous = last_number.get(kind)
            expected = (1, 2) if previous is None else (previous + 1, previous + 2)

            if int(number) not in expected:

                if not is_toc_restart(accepted[kind], index, int(number), lines):
                    continue

                # The headings so far were a table of contents: unmark them
                for toc_index in accepted.pop(kind):
                    lines[toc_index]["is_heading"] = False
                    lines[toc_index]["clause_number"] = None

            last_number[kind] = int(number)
            accepted[kind].append(index)

        line["is_heading"] = True
        line["clause_number"] = number
        line["kind"] = kind

    return lines


def is_caps_title(text):
    """
    A short all-caps line such as "SERVICES PROVIDED TO THE CUSTOMER".
    """

    return (
        len(text) <= 60
        and text == text.upper()
        and bool(re.search(r"[A-Z]{3}", text))
        and not text.endswith((",", ";"))
    )


def detect_caps_headings(lines):
    """
    Last fallback for contracts whose headings carry no number at all:
    short all-caps lines become headings.
    """

    for line in lines:

        line["is_heading"] = is_caps_title(line["text"])
        line["clause_number"] = None
        line["kind"] = "caps" if line["is_heading"] else None

    return lines


def heading_title(text):
    """
    "ARTICLE 1 DEFINITIONS ..... 1" -> "definitions", for comparing a heading
    with its table of contents entry.
    """

    title = re.sub(TOC_LABEL_PATTERN, "", text, count=1)
    title = re.sub(r"(\.{3,}|\s)\d{1,3}$", "", title)

    return re.sub(r"[^a-z]", "", title.lower())


def is_toc_restart(accepted_indexes, index, number, lines):
    """
    True when numbering restarts at the first number after a table of
    contents: either the run of headings so far had almost no text between
    them, or this heading repeats the title of an earlier one.
    """

    if not accepted_indexes:
        return False

    # A TOC may skip the first entry, so restart at 1 or at its first number
    if number not in (1, int(lines[accepted_indexes[0]]["clause_number"])):
        return False

    between = lines[accepted_indexes[0] : index]
    chars_per_heading = sum(len(line["text"]) for line in between) / len(accepted_indexes)

    if chars_per_heading < MAX_TOC_CHARS_PER_HEADING:
        return True

    # Every heading so far sits in the first few percent of the document
    chars_before = sum(len(line["text"]) for line in lines[:index])
    total_chars = sum(len(line["text"]) for line in lines)

    if len(accepted_indexes) >= 3 and chars_before < 0.15 * total_chars:
        return True

    title = heading_title(lines[index]["text"])
    earlier = lines[: accepted_indexes[0] + 1] + [lines[i] for i in accepted_indexes]

    return bool(title) and any(
        heading_number(line["text"]) == str(number) and heading_title(line["text"]) == title
        for line in earlier
    )


def split_heading(text):
    """
    Splits a long heading line into (title, body offset).

    "4. Term and Termination. The term of this Agreement..." ->
    ("4. Term and Termination.", offset of "The term..."). If no short title
    can be found, the whole line is body and the title is shortened.
    """

    if len(text) <= MAX_HEADING_LENGTH:
        return text, None

    match = re.match(r"^(.{3,%d}?[.:])\s+" % MAX_HEADING_LENGTH, text)

    if match and len(match.group(1)) > 4:
        return match.group(1), match.end()

    return text[:60].rstrip() + "...", 0


# -------------------------------
# Create Clause Objects
# -------------------------------


def new_clause(heading, clause_number, page):

    return {
        "heading": heading,
        "clause_number": clause_number,
        "page": page,
        "sub_clauses": [],
        # (text, start) segments of the sub-clause (or intro text) being built
        "_segments": [],
        "_number": None,
        "_page": page,
    }


def flush_sub_clause(clause):

    text, origin = join_segments(clause["_segments"])

    if text:
        clause["sub_clauses"].append(
            {
                "number": clause["_number"],
                "text": text,
                "page": clause["_page"],
                "start": origin[0] if origin else None,
                "end": origin[-1] + 1 if origin else None,
                # Offset in the source text of every character (plain text only)
                "origin": origin,
            }
        )

    clause["_segments"] = []


def finish_clause(clause, clauses):

    flush_sub_clause(clause)

    if not clause["sub_clauses"]:

        if clause["heading"] == "PREAMBLE":
            return

        # A heading with no body: keep it rather than silently dropping it
        logger.warning("Clause '%s' has no body text; keeping heading only", clause["heading"])
        clause["sub_clauses"].append(
            {
                "number": None,
                "text": clause["heading"],
                "page": clause["page"],
                "start": None,
                "end": None,
                "origin": None,
            }
        )

    for key in ("_segments", "_number", "_page"):
        del clause[key]

    clause["content"] = " ".join(s["text"] for s in clause["sub_clauses"])
    clauses.append(clause)


def starts_next_clause(clause, number):
    """
    True when a sub-clause number belongs to the next clause in sequence
    (3.1 after clause 2, or 1.1 / 2.1 straight after the preamble).
    """

    current = clause["clause_number"]

    if clause["heading"] == "PREAMBLE":
        return number in ("1", "2")

    return bool(current and current.isdigit() and int(number) == int(current) + 1)


def pop_caps_title(clause):
    """
    Removes and returns the last line of the clause if it is a short
    all-caps title such as "GENERAL PROVISIONS".
    """

    if not clause["_segments"]:
        return None

    text = clean_text(clause["_segments"][-1][0])

    if len(text) <= 60 and re.search(r"[A-Z]{3}", text) and text == text.upper():
        clause["_segments"].pop()
        return text

    return None


SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "this", "with"}


def looks_like_title(text):
    """
    "Parties to this Joint Venture Contract" or "TERMINATION", but not a
    wrapped body line like '"Affiliate" means, in relation to Party A'.
    """

    if len(text) > MAX_HEADING_LENGTH or SUB_CLAUSE_PATTERN.match(text) or text.endswith((",", ";")):
        return False

    # Definitions and obligations are sentences, however capitalised
    if text.startswith(("\"", "“")) or re.search(r"\b(means|shall)\b", text, re.IGNORECASE):
        return False

    words = [w.strip("\"'“”()") for w in text.split()]
    words = [w for w in words if w and w.lower() not in SMALL_WORDS]

    if not words:
        return False

    capitalised = sum(w[0].isupper() for w in words)

    return capitalised / len(words) >= 0.8


def build_clauses(lines, implicit_clauses=False):
    """
    Groups lines into clause objects.

    Text before the first heading becomes a PREAMBLE clause. Inside a clause,
    a line starting "N.M" where N is the clause's own number starts a new
    sub-clause, so a cross-reference to another clause does not split it.

    With implicit_clauses, a sub-clause numbered for the next clause (3.1
    after clause 2) also starts that clause. This is a fallback for contracts
    whose headings carry no number at all.

    Output:
    [
        {
            heading: "6. LIMITATION OF LIABILITY",
            clause_number: "6",
            page: 3,
            content: "...",
            sub_clauses: [{number: "6.1", text: "...", page: 3, start, end, origin}, ...]
        }
    ]
    """

    clauses = []

    current = new_clause("PREAMBLE", None, lines[0]["page"] if lines else 1)

    # True after a bare label like "Article 2" whose title is on the next line
    needs_title = False

    for line in lines:

        raw = line.get("raw", line["text"])
        start = line.get("start")

        if needs_title:

            needs_title = False

            if looks_like_title(line["text"]) and not line["is_heading"]:
                current["heading"] += " " + line["text"]
                continue

        if line["is_heading"]:

            finish_clause(current, clauses)

            title, body_offset = split_heading(raw)
            current = new_clause(clean_text(title), line["clause_number"], line["page"])

            if body_offset is None:
                needs_title = line["kind"] != "caps" and not heading_title(title)
                continue

            # The rest of a long heading line is body text
            raw = raw[body_offset:]
            start = None if start is None else start + body_offset

        match = SUB_CLAUSE_PATTERN.match(raw)

        if implicit_clauses and match and starts_next_clause(current, match.group(1)):

            # Only sub-clauses are numbered ("INTERPRETATION" / "1.1 ..."), so
            # the next N.1 starts clause N, titled by a caps line just above it
            title = pop_caps_title(current) or f"Clause {match.group(1)}"
            finish_clause(current, clauses)
            current = new_clause(title, match.group(1), line["page"])

        if match and match.group(1) == current["clause_number"]:

            flush_sub_clause(current)
            current["_number"] = f"{match.group(1)}.{match.group(2)}"

        if not current["_segments"]:
            current["_page"] = line["page"]

        current["_segments"].append((raw, start))

    finish_clause(current, clauses)

    return clauses


# -------------------------------
# Main Parser Functions
# -------------------------------


def count_headings(lines):

    return sum(line["is_heading"] for line in lines)


def parse_lines(lines, use_fonts=True):
    """
    Detects headings and builds clauses, relaxing the rules step by step
    until at least 3 clauses are found:

    1. numbered headings that are bold/larger (PDF only) and in sequence
    2. numbered headings in sequence
    3. clauses inferred from sub-clause numbering (1.1, 2.1, ...)
    4. short all-caps lines as headings
    5. any numbered heading, in sequence or not
    """

    body_font = statistics.median(line["font_size"] for line in lines)

    attempts = [
        {"require_emphasis": True, "require_sequence": True},
        {"require_emphasis": False, "require_sequence": True},
    ]

    if not use_fonts:
        attempts = attempts[1:]

    for attempt in attempts:

        lines = detect_headings(lines, body_font, **attempt)

        if count_headings(lines) >= 3:
            return build_clauses(lines)

        logger.warning("Fewer than 3 headings found with %s; relaxing", attempt)

    clauses = build_clauses(lines, implicit_clauses=True)

    if sum(c["heading"] != "PREAMBLE" for c in clauses) >= 3:
        return clauses

    logger.warning("No sub-clause numbering either; trying all-caps headings")
    lines = detect_caps_headings(lines)

    if count_headings(lines) >= 3:
        return build_clauses(lines)

    logger.warning("No all-caps headings either; relaxing the sequence check")
    lines = detect_headings(lines, body_font, require_emphasis=False, require_sequence=False)

    return build_clauses(lines)


def parse_contract(pdf_bytes):

    lines = extract_pdf_lines(pdf_bytes)

    if not lines:
        logger.warning("No text found in PDF (it may be scanned); OCR is not supported yet")
        return []

    lines = remove_headers_footers(lines)

    return parse_lines(lines, use_fonts=True)


def parse_text(text):
    """
    Parses a plain-text contract (e.g. CUAD). Sub-clause `start` / `end` are
    offsets into `text`, so labelled answer spans can be matched to chunks.
    """

    lines = remove_text_noise(extract_text_lines(text))

    if not lines:
        return []

    return parse_lines(lines, use_fonts=False)
