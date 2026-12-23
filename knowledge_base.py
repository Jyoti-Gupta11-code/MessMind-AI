"""Local FSSAI document acquisition, provenance, and latent semantic retrieval."""

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROOT = Path(__file__).resolve().parent / "knowledge_base"
MAX_BYTES = 48 * 1024 * 1024
MODEL = "messmind-tfidf-lsa-v1"
HOSTS = {"fssai.gov.in", "www.fssai.gov.in", "foscos.fssai.gov.in",
         "fostac.fssai.gov.in", "fostacold.fssai.gov.in", "southregion.fssai.gov.in"}
SOURCES = (
    ("catering", "Food Industry Guide: Catering Sector", "guidance", None, "2018 posting",
     "https://fssai.gov.in/docs/business/guidance/Guidance_Document_Catering_Sector_19_01_2018.pdf"),
    ("licensing-2011", "Licensing and Registration of Food Businesses Regulations, 2011",
     "regulation", "2011", "original notification",
     "https://foscos.fssai.gov.in/assets/docs/FoodsafetyandStandardsregulation2011.pdf"),
    ("licensing-compendium", "Licensing and Registration Compendium", "compendium", "2026-12-04", "III",
     "https://www.fssai.gov.in/docs/food-law/regulations/Comp_Licensing_Registration_Version_III_04_12_2026.pdf"),
    ("catering-training", "FoSTaC Basic Catering English Manual", "training", None, "English",
     "https://fostac.fssai.gov.in/doc/Basic%20Catering%20English.pdf"),
    ("eat-right", "Eat Right India Handbook", "guidance", None, "2020 posting",
     "https://fssai.gov.in/docs/EATRIGHTINDIA/PDF/upload_knowledge_hub_768455f3cb1439357cEat_Right_India_Handbook_19_08_2020.pdf"),
)


@dataclass(frozen=True)
class ChunkSettings:
    size: int = 140
    overlap: int = 25

    def __post_init__(self):
        if type(self.size) is not int or type(self.overlap) is not int or not (
            40 <= self.size <= 400 and 0 <= self.overlap < self.size
        ):
            raise ValueError("Use a chunk size of 40–400 words and a smaller nonnegative overlap.")


def check_url(url):
    value = urlsplit(url)
    if (value.scheme != "https" or value.hostname not in HOSTS or value.username or value.password
            or value.port not in (None, 443)):
        raise ValueError("URL is outside the approved FSSAI HTTPS sources.")


class OfficialRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_pdf(url):
    check_url(url)
    with build_opener(OfficialRedirects()).open(
        Request(url, headers={"User-Agent": "MessMind local document index/1.0"}), timeout=20,
    ) as response:
        check_url(response.geturl())
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Official PDF exceeds the 48 MiB download limit.")
    if not data.startswith(b"%PDF-"):
        raise ValueError("The official endpoint did not return PDF content.")
    return data


def extract_pages(data, suffix):
    if suffix == ".txt":
        return [data.decode("utf-8-sig")]
    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.CRITICAL)
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted or len(reader.pages) > 350:
        raise ValueError("Encrypted PDFs and PDFs over 350 pages are unsupported.")
    return [page.extract_text() or "" for page in reader.pages]


INJECTION = re.compile(
    r"ignore (?:all |any |the )?(?:previous|prior|system) instructions|system prompt|developer message|"
    r"reveal .{0,45}(?:secret|api key|credential)|<\|(?:system|assistant|im_start)", re.I
)


def chunks(pages, settings):
    for page, source in enumerate(pages, 1):
        lines = [re.sub(r"\s+", " ", line).strip() for line in source.splitlines()
                 if not INJECTION.search(line) and "gsk_" not in line.casefold()]
        section = next((line for line in lines if 8 <= len(line) <= 100 and
                        (line.isupper() or re.match(r"\d+(?:\.\d+)*[. )]", line))), None)
        words = " ".join(lines).split()
        for start in range(0, len(words), settings.size - settings.overlap):
            part = " ".join(words[start:start + settings.size])
            if part:
                yield page, section, part
            if start + settings.size >= len(words):
                break


STOP = set("a an and are as at be by for from has have in is it of on or that the this to was were will with".split())
ALIASES = {
    "cold": ("temperature", "holding", "hot", "serving"),
    "warm": ("temperature", "holding"), "hygiene": ("sanitation", "cleaning", "handwashing"),
    "menu": ("nutrition", "diet", "campus"), "pest": ("contamination", "sanitation"),
}


def terms(value):
    words = [word for word in re.findall(r"[a-z][a-z0-9]+", value.lower()) if word not in STOP]
    counts = Counter(words)
    for word in set(words):
        counts.update(ALIASES.get(word, ()))
    return counts


def train(passages):
    import numpy as np

    tokens = [terms(text) for text in passages]
    frequencies = Counter(term for row in tokens for term in row)
    vocabulary = {word: i for i, (word, _) in enumerate(frequencies.most_common(4500))}
    matrix = np.zeros((len(tokens), len(vocabulary)), dtype=np.float32)
    for i, row in enumerate(tokens):
        for word, count in row.items():
            if word in vocabulary:
                matrix[i, vocabulary[word]] = 1 + np.log(count)
    idf = np.log((len(tokens) + 1) / ((matrix > 0).sum(axis=0) + 1)) + 1
    matrix *= idf
    rank = min(96, *matrix.shape)
    rng = np.random.default_rng(21)
    q, _ = np.linalg.qr(matrix @ rng.standard_normal((matrix.shape[1], rank), dtype=np.float32))
    _, _, basis = np.linalg.svd(q.T @ matrix, full_matrices=False)
    vectors = matrix @ basis.T
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, words=np.array(list(vocabulary)), idf=idf, basis=basis, vectors=vectors)
    return buffer.getvalue()


class KnowledgeBase:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.db = self.root / "index.sqlite3"

    def connect(self):
        self.root.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY, source_key TEXT UNIQUE NOT NULL, title TEXT NOT NULL,
                kind TEXT NOT NULL, url TEXT, published TEXT, downloaded TEXT NOT NULL,
                version TEXT NOT NULL, checksum TEXT NOT NULL, filename TEXT NOT NULL,
                size INTEGER NOT NULL, overlap INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id)
                    ON DELETE CASCADE, page INTEGER NOT NULL, section TEXT, text TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS vector_index (id INTEGER PRIMARY KEY CHECK(id=1), model TEXT, data BLOB);
            CREATE TABLE IF NOT EXISTS sync_state (id INTEGER PRIMARY KEY CHECK(id=1), last_sync TEXT, outcomes TEXT);
        """)
        return connection

    def status(self):
        with closing(self.connect()) as connection:
            documents = [dict(row) for row in connection.execute("""
                SELECT d.*, (SELECT count(*) FROM chunks c WHERE c.document_id=d.id) AS chunks
                FROM documents d ORDER BY kind,title
            """)]
            sync = connection.execute("SELECT last_sync,outcomes FROM sync_state").fetchone()
            return {"model": MODEL, "documents": documents, "chunks": sum(row["chunks"] for row in documents),
                    "last_sync": sync[0] if sync else None, "outcomes": json.loads(sync[1]) if sync else []}

    def ingest_batch(self, files, settings):
        outcomes = []
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            for metadata, data, suffix in files:
                key, title, kind, published, version, url = metadata
                checksum = hashlib.sha256(data).hexdigest()
                prior = connection.execute("SELECT * FROM documents WHERE source_key=?", (key,)).fetchone()
                binary_dir = self.root / "documents"
                binary_dir.mkdir(exist_ok=True)
                filename = checksum + suffix
                binary = binary_dir / filename
                if not binary.exists() or hashlib.sha256(binary.read_bytes()).hexdigest() != checksum:
                    binary.write_bytes(data)
                if prior and (prior["checksum"], prior["size"], prior["overlap"]) == (
                    checksum, settings.size, settings.overlap
                ):
                    outcomes.append({"title": title, "status": "unchanged"})
                    continue
                try:
                    entries = [entry for entry in chunks(extract_pages(data, suffix), settings) if terms(entry[2])]
                    if not entries or len(entries) > 5000:
                        raise ValueError("No indexable text or too many chunks; scanned PDFs require OCR first.")
                except Exception as error:
                    outcomes.append({"title": title, "url": url, "status": "failed", "filename": filename, "error":
                                     str(error) if isinstance(error, ValueError) else type(error).__name__})
                    continue
                connection.execute("DELETE FROM documents WHERE source_key=?", (key,))
                document = connection.execute("""
                    INSERT INTO documents(source_key,title,kind,url,published,downloaded,version,
                        checksum,filename,size,overlap) VALUES(?,?,?,?,?,?,?,?,?,?,?)
                """, (key, title, kind, url, published, now(), version, checksum, filename,
                      settings.size, settings.overlap))
                connection.executemany("INSERT INTO chunks(document_id,page,section,text) VALUES(?,?,?,?)",
                                       ((document.lastrowid, *entry) for entry in entries))
                outcomes.append({"title": title, "status": "indexed", "chunks": len(entries)})
            if any(item["status"] == "indexed" for item in outcomes):
                rows = connection.execute("SELECT text FROM chunks ORDER BY id LIMIT 2501").fetchall()
                if len(rows) > 2500:
                    raise ValueError("The local index is limited to 2500 chunks. Increase chunk size.")
                packed = train([row[0] for row in rows])
                connection.execute("INSERT OR REPLACE INTO vector_index VALUES(1,?,?)", (MODEL, packed))
        return outcomes

    def sync(self, settings=ChunkSettings(), *, fetch=fetch_pdf, refresh=False):
        files, failures = [], []
        status = self.status() if not refresh else {"documents": [], "outcomes": []}
        cached = {row["url"]: row["filename"]
                  for row in status["outcomes"] + status["documents"]
                  if row.get("url") and re.fullmatch(r"[a-f0-9]{64}\.pdf", row.get("filename", ""))}
        for source in SOURCES:
            try:
                filename = cached.get(source[-1])
                data = None
                if filename:
                    local = self.root / "documents" / filename
                    if local.is_file():
                        candidate = local.read_bytes()
                        if hashlib.sha256(candidate).hexdigest() == local.stem:
                            data = candidate
                files.append((source, data if data is not None else fetch(source[-1]), ".pdf"))
            except (OSError, ValueError) as error:
                failures.append({"title": source[1], "url": source[-1], "status": "failed", "error": str(error)})
        outcomes = self.ingest_batch(files, settings) + failures
        with closing(self.connect()) as connection, connection:
            connection.execute("INSERT OR REPLACE INTO sync_state VALUES(1,?,?)", (now(), json.dumps(outcomes)))
        return outcomes

    def upload(self, title, suffix, data, kind, settings=ChunkSettings()):
        if (suffix not in (".pdf", ".txt") or kind not in ("institutional", "sample", "unverified")
                or not data or len(data) > MAX_BYTES or not isinstance(title, str) or not 1 <= len(title.strip()) <= 160
                or not title.isprintable() or "gsk_" in title.casefold()):
            raise ValueError("Choose a valid PDF or UTF-8 text document, title and source type.")
        if suffix == ".pdf" and not data.startswith(b"%PDF-"):
            raise ValueError("File content is not PDF.")
        key = "upload:" + hashlib.sha256(data).hexdigest()
        return self.ingest_batch([((key, title, kind, None, "user supplied", None), data, suffix)], settings)

    def citation_records(self, ids):
        ids = tuple(ids)
        if not ids or len(ids) > 10 or any(type(item) is not int for item in ids):
            return {}
        markers = ",".join("?" for _ in ids)
        with closing(self.connect()) as connection:
            return {row["id"]: dict(row) for row in connection.execute(f"""
                SELECT c.id,c.page,c.section,c.text,d.title,d.kind,d.url,d.version,d.checksum
                FROM chunks c JOIN documents d ON d.id=c.document_id WHERE c.id IN ({markers})
            """, ids)}

    def search(self, query, *, top_k=4, minimum=0.12, kind="all"):
        import numpy as np

        if (not isinstance(query, str) or not 1 <= len(query.strip()) <= 500
                or "gsk_" in query.casefold() or type(top_k) is not int or not 1 <= top_k <= 10
                or not 0 <= minimum <= 1
                or kind not in ("all", "official", "guidance", "training", "regulation", "compendium",
                                "institutional", "sample", "unverified")):
            raise ValueError("Invalid search query, bounds or source filter.")
        with closing(self.connect()) as connection:
            connection.execute("BEGIN")
            saved = connection.execute("SELECT data FROM vector_index WHERE model=?", (MODEL,)).fetchone()
            if saved is None:
                return []
            rows = connection.execute("""
                SELECT c.id,c.page,c.section,c.text,d.title,d.kind,d.url,d.version,d.checksum
                FROM chunks c JOIN documents d ON d.id=c.document_id ORDER BY c.id
            """).fetchall()
        with np.load(io.BytesIO(saved[0]), allow_pickle=False) as index:
            vocabulary = {word: i for i, word in enumerate(index["words"])}
            query_vector = np.zeros(len(vocabulary))
            for word, count in terms(query).items():
                if word in vocabulary:
                    query_vector[vocabulary[word]] = 1 + np.log(count)
            vector = (query_vector * index["idf"]) @ index["basis"].T
            norm = np.linalg.norm(vector)
            if norm < 1e-9:
                return []
            scores = index["vectors"] @ (vector / norm)
            accepted = []
            for i in np.argsort(-scores, kind="stable"):
                row = rows[i]
                if scores[i] <= 0 or scores[i] < minimum:
                    break
                if kind == "all" or (kind == "official" and row["url"]) or kind == row["kind"]:
                    accepted.append(dict(row) | {"score": round(min(1.0, float(scores[i])), 4)})
                if len(accepted) == top_k:
                    break
            return accepted


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sync", "status", "search", "upload"))
    parser.add_argument("value", nargs="?")
    parser.add_argument("--size", type=int, default=140)
    parser.add_argument("--overlap", type=int, default=25)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    base = KnowledgeBase()
    config = ChunkSettings(args.size, args.overlap)
    if args.action == "sync":
        result = base.sync(config, refresh=args.refresh)
    elif args.action == "status":
        result = base.status()
    elif args.action == "search" and args.value:
        result = base.search(args.value)
    elif args.action == "upload" and args.value:
        local = Path(args.value)
        result = base.upload(local.name, local.suffix.lower(), local.read_bytes(), "unverified", config)
    else:
        parser.error("Supply a query or local file path.")
    print(json.dumps(result, ensure_ascii=True, indent=2))
