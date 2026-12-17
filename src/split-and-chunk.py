import hashlib
import os

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# langchain implementation to embed

# create paths to the repo root
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

raw_dir = os.path.join(repo_root, "data", "raw")
os.makedirs(raw_dir, exist_ok=True)

emb_dir = os.path.join(repo_root, "data", "embeddings")
os.makedirs(emb_dir, exist_ok=True)
print(f"Writing embedding files to: {emb_dir}")

# load from your saved files
loader = DirectoryLoader(
    str(raw_dir), 
    glob="*.txt",
    loader_cls=lambda path: TextLoader(path, encoding="utf-8")
)
documents = loader.load()

print(f"Loaded {len(documents)} PyTorch documentation files")
if not documents:
    raise FileNotFoundError(f"No .txt documentation files found in {raw_dir}; run src/scraper.py first.")

for document in documents:
    source_header, separator, content = document.page_content.partition("\n\n")
    if source_header.startswith("Source:") and separator:
        document.metadata["url"] = source_header.removeprefix("Source:").strip()
        document.page_content = content
    else:
        document.metadata["url"] = document.metadata["source"]

# basic chunking - to improve this try semantic chunking based on function or class (like page i.e. .nn.html, etc.)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=120,
    separators=["\n\n", "\n", "```"]  # Code-aware splits
)
splits = text_splitter.split_documents(documents)

print(f"Created {len(splits)} chunks from {len(documents)} documents")

# create vectorstore
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
vectorstore = Chroma(
    persist_directory=str(emb_dir),
    embedding_function=embeddings,
    collection_name="pytorch_docs",
)
existing_ids = vectorstore.get(include=[])["ids"]
if existing_ids:
    vectorstore.delete(ids=existing_ids)

vectorstore.add_documents(
    documents=splits,
    ids=[
        hashlib.sha256(
            f"{document.metadata.get('source', '')}:{index}".encode("utf-8")
        ).hexdigest()
        for index, document in enumerate(splits)
    ],
)

stored_chunks = len(vectorstore.get(include=[])["ids"])
print(f"Persistent store contains {stored_chunks} chunks at: {emb_dir}")