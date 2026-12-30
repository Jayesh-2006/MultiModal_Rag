"""Prepare fixed public and original corpora through ordinary SDK file formats."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("data/part5")
ARXIV = "vidore/arxivqa_test_subsampled"
REVISION = "b8a106812c8682bab08935cf5d1b4566c82562de"


def save_json(path, data, *, exclusive=False):
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def prepare_public():
    root = ROOT / "arxiv"
    corpus = root / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    if (corpus / "figures.pdf").is_file() and (root / "queries.json").is_file():
        print("Reusing the prepared ViDoRe sample", flush=True)
        return
    # Fixed offsets sampled across the viewer split without examining retrieval performance.
    params = {"dataset": ARXIV, "config": "default", "split": "test", "length": 6}
    pages, queries, image_ids = [], [], {}
    for offset in (0, 125, 250, 375):
        url = "https://datasets-server.huggingface.co/rows?" + urlencode(params | {"offset": offset})
        with urlopen(url, timeout=35) as response:
            rows = json.load(response)["rows"]
        if len(rows) != 6:
            raise ValueError(f"Expected six viewer rows at offset {offset}")
        for item in rows:
            row = item["row"]
            asset = row["image"]["src"]
            if f"/{REVISION}/" not in asset:
                raise ValueError("Viewer assets no longer refer to the pinned dataset revision")
            with urlopen(asset, timeout=35) as response:
                data = response.read(5_000_001)
            if len(data) > 5_000_000:
                raise ValueError("Unexpectedly large figure image")
            digest = sha256(data).hexdigest()
            if digest not in image_ids:
                with Image.open(BytesIO(data)) as image:
                    pages.append(image.convert("RGB"))
                image_ids[digest] = len(pages)
            queries.append({
                "id": f"arxiv-{item['row_idx']}", "question": row["query"],
                "group": "scientific figure", "gold": [f"figures.pdf#{image_ids[digest]}"],
                "original_image": row["image_filename"], "sha256": digest,
            })
    pages[0].save(corpus / "figures.pdf", save_all=True, append_images=pages[1:], resolution=160)
    save_json(root / "queries.json", queries)
    print(f"Prepared {len(queries)} ViDoRe queries and {len(pages)} figure pages", flush=True)


def make_pdf(path):
    """Write one born-digital letter page with native text and a ruled table."""
    commands = [
        "BT /F1 21 Tf 55 727 Td (Field Capacity Ledger) Tj ET",
        "BT /F1 12 Tf 55 690 Td (Published capacity for the relay sites.) Tj ET",
        "BT /F1 12 Tf 55 662 Td (Fallback relay thresholds are discussed in the operating handbook.) Tj ET",
    ]
    for y in (623, 593, 563, 533, 503):
        commands.append(f"55 {y} m 495 {y} l S")
    for x in (55, 265, 495):
        commands.append(f"{x} 503 m {x} 623 l S")
    for y, left, right in [(604, "Relay", "Capacity (crates)"), (574, "Sable", "72"),
                           (544, "Oriel", "90"), (514, "Tern", "54")]:
        commands.append(f"BT /F1 13 Tf 66 {y} Td ({left}) Tj ET")
        label = right.replace("(", r"\(").replace(")", r"\)")
        commands.append(f"BT /F1 13 Tf 278 {y} Td ({label}) Tj ET")
    body = "\n".join(commands).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources "
        b"<< /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(body)} >>\nstream\n".encode() + body + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(output)
    output.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(output)


def prepare_mixed(dataset="mixed"):
    corpus = ROOT / dataset / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    files = {
        "handbook.md": "# Night Dispatch Handbook\n\n"
                       "Mira Vale owns the Juniper night dispatch register. "
                       "The dispatcher logs overnight anomalies in the Amber Ledger. "
                       "The reserve carrier is listed in the wiring sheet.\n",
        "audit.md": "# Weekly Audit Card\n\n"
                    "The weekly audit closes every Thursday at 18:00 UTC. "
                    "Review published relay capacities and log their maintenance status.\n",
        "relay.py": "FALLBACK_RELAY_THRESHOLD = 37\n\n"
                    "def reserve_needed(queue_depth: int) -> bool:\n"
                    "    return queue_depth >= FALLBACK_RELAY_THRESHOLD\n",
        "audit_tools.py": "def archive_slot(day: int) -> int:\n    return day % 7\n",
        "parcel.py": "def padded_boxes(box_count: int) -> int:\n"
                     "    return box_count + 2\n",
    }
    for name, content in files.items():
        (corpus / name).write_text(content, encoding="utf-8")
    make_pdf(corpus / "capacity.pdf")

    font = ImageFont.load_default(size=29)
    title = ImageFont.load_default(size=36)
    image = Image.new("RGB", (780, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.text((32, 22), "Juniper reserve wiring", font=title, fill="black")
    for x, label, color in [(65, "Oriel", "#f4b761"), (298, "Sable", "#7fdfb2"), (535, "Tern", "#a4a7ec")]:
        draw.rounded_rectangle((x, 132, x + 176, 244), 15, fill=color, outline="black", width=3)
        draw.text((x + 30, 170), label, font=font, fill="black")
    draw.line((386, 244, 386, 333), fill="#6024a0", width=12)
    draw.polygon([(365, 280), (407, 280), (386, 248)], fill="#6024a0")
    draw.text((268, 345), "Reserve carrier", font=font, fill="black")
    image.save(corpus / "wiring.png")

    image = Image.new("RGB", (780, 410), "white")
    draw = ImageDraw.Draw(image)
    draw.text((32, 20), "Night dispatch anomalies", font=title, fill="black")
    draw.line((95, 82, 95, 325, 725, 325), fill="black", width=4)
    for x, height, label in [(170, 70, "Mon"), (353, 160, "Tue"), (545, 112, "Wed")]:
        draw.rectangle((x, 325 - height, x + 95, 325), fill="#397598")
        draw.text((x + 13, 343), label, font=font, fill="black")
    image.save(corpus / "anomalies.png")
    print(f"Prepared {len(files) + 3} mixed sources", flush=True)


def prepare_quality():
    """Extend the synthetic corpus in a separate evaluation directory."""
    prepare_mixed("quality")
    corpus = ROOT / "quality" / "corpus"
    (corpus / "notice.txt").write_text("The observatory opens at 07:15.\n" + ":" * 1200, encoding="utf-8")
    scan = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(scan)
    draw.text((46, 60), "Field projects", fill="black", font=ImageFont.load_default(size=52))
    draw.text((46, 160), "Cedar Beacon and Quartz Survey", fill="black", font=ImageFont.load_default(size=40))
    draw.ellipse((110, 260, 270, 420), fill="green")
    scan.save(corpus / "portfolio.pdf")


if __name__ == "__main__":
    if sys.argv[1:] == ["public"]:
        prepare_public()
    elif sys.argv[1:] == ["quality"]:
        prepare_quality()
    elif not sys.argv[1:]:
        prepare_mixed()
    else:
        raise SystemExit("Expected no argument for mixed corpus or 'public' for ViDoRe")
