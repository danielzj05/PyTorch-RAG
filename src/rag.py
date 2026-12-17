import argparse
import sys
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_chroma import Chroma
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import PromptTemplate
from transformers import pipeline
from pathlib import Path

# create paths to the repo root
repo_root = Path(__file__).resolve().parents[1]
emb_dir = repo_root / "data" / "embeddings"

# Load the same embedding model used when building the index.
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
    query_encode_kwargs={
        "normalize_embeddings": True,
        "prompt": "Represent this sentence for searching relevant passages: ",
    },
)

vectorstore = Chroma(
    persist_directory=str(emb_dir),
    embedding_function=embeddings,
    collection_name="pytorch_docs",
)

llm_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    device=-1,
    max_new_tokens=128,
    do_sample=False,
)

llm = HuggingFacePipeline(pipeline=llm_pipeline)

template = """Answer in one sentence using only the PyTorch documentation context. If it does not answer the question, say 'Not found in provided documentation.'

{context}

Question: {input}
Answer:
"""

prompt = PromptTemplate(template=template, input_variables=["context", "input"])

document_prompt = PromptTemplate.from_template("Source: {url}\n{page_content}")
combine_docs_chain = create_stuff_documents_chain(
    llm,
    prompt,
    document_prompt=document_prompt,
)
qa_chain = create_retrieval_chain(
    vectorstore.as_retriever(search_kwargs={"k": 1}),
    combine_docs_chain,
)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Ask a question about the indexed PyTorch documentation.")
    parser.add_argument("question", nargs="?", help="Question to answer using the documentation.")
    args = parser.parse_args()

    question = (args.question or input("Ask a PyTorch question: ")).strip()
    if not question:
        parser.error("question cannot be empty")

    result = qa_chain.invoke({"input": question})
    print(f"Question: {question}")
    if not result["context"]:
        print("Not found in provided documentation.")
    else:
        print(f"Answer: {result['answer']}")


if __name__ == "__main__":
    main()