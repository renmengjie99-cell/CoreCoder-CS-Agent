"""把 data/cs/kb/*.md 切片、向量化，写入 data/cs/kb.db。"""

from pathlib import Path

from corecoder.rag.store import LocalVectorStore

KB_DIR = Path("data/cs/kb")


def parse_front_matter(text: str):
    """拆出 KB 的 front matter 和正文。"""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) != 3:
        return {}, text
    meta = {}
    for line in parts[1].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, parts[2].lstrip("\n")


def main() -> None:
    store = LocalVectorStore()
    store.conn.execute("DELETE FROM chunks")
    store.conn.commit()

    total = 0
    for md in sorted(KB_DIR.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        meta, body = parse_front_matter(text)
        title = meta.get("title") or md.stem
        n = store.add_document(
            md.stem,
            title,
            body,
            source=meta.get("source", ""),
            effective_date=meta.get("effective_date", ""),
        )
        print(f"{md.stem}: {n} chunks")
        total += n

    print(f"indexed {total} chunks -> {store.path}")
    store.conn.close()


if __name__ == "__main__":
    main()