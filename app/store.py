"""Document store: text extraction, chunking and TF-IDF retrieval."""
import io

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CHUNK, OVERLAP = 800, 150


class Store:
    def __init__(self):
        self.clear()

    def clear(self):
        self.chunks: list[dict] = []
        self.files: dict[str, int] = {}
        self.vec = None
        self.mat = None

    @property
    def ready(self) -> bool:
        return self.mat is not None

    def _reindex(self):
        if not self.chunks:
            self.vec = self.mat = None
            return
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
        self.mat = self.vec.fit_transform([c["text"] for c in self.chunks])

    def add(self, name: str, data: bytes) -> int:
        if name.lower().endswith(".pdf"):
            text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
        else:
            text = data.decode("utf-8", errors="ignore")
        text = " ".join(text.split())
        n = 0
        for i in range(0, max(len(text), 1), CHUNK - OVERLAP):
            piece = text[i : i + CHUNK]
            if len(piece.strip()) > 20:
                self.chunks.append({"source": name, "text": piece})
                n += 1
        self.files[name] = self.files.get(name, 0) + n
        self._reindex()
        return n

    def similarities(self, texts: list[str]):
        """Cosine similarity matrix of shape (len(texts), n_chunks)."""
        return cosine_similarity(self.vec.transform(texts), self.mat)


store = Store()
