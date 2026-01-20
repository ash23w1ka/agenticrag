from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.embedding import EmbeddingPipeline

if __name__ == "__main__":

    docs = load_all_documents("data")
    chunks=EmbeddingPipeline().chunk_documents(docs)
    chunkvectors=EmbeddingPipeline().embed_chunks(chunks)
    print(chunkvectors)
    store =FaissVectorStore("faiss_store")

    # Build only once, then comment it
    store.build_from_documents(docs)

    store.load()

    #rag_search = RAGSearch(store)

    #query = "What is Generic Object Detection?"
    #summary = rag_search.search_and_summarize(query, top_k=3)

    #print("\nSummary:\n", summary)
