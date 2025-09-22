# importing libraries
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader
from sentence_transformers import SentenceTransformer
from langchain.retrievers import ParentDocumentRetriever

"""
Creating a RAG Pipeline 
    - Load the data
    - Splitting to chunks
    - Create embeddings: embed the chunks as well as the user queries
    - Store embeddings 
"""

file_path="filepath"

# the embedding model
model=SentenceTransformer("all-MiniLM-L6-v2")

class MiniEmbeddings:
    def embed_documents(self,docs):
        return model.encode(docs, batch_size=10, normalize_embeddings=True,show_progress_bar=True).tolist()
    
    def embed_query(self,query):
        return model.encode([query], normalize_embeddings=True).tolist()[0]
    
# loading the pdf
def load_pdf(file_path):
    loader=PyMuPDFLoader(file_path)
    text=loader.load()
    return text

# splitting texts extracted from the pdf into chunks
def text_to_chunks(text):
    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50
    )
    docs=text_splitter.create_documents(text)
    return docs 


# storing the chunks into a vector database
def store_docs(docs):
    chroma_db=Chroma.from_documents(
        collection_name="Kenyan-Constitution",
        embedding_function=MiniEmbeddings(),
        documents=docs,
        persist_directory="/.chroma"
    )
    chroma_db.persist()


def main():
    print("Running...")
    text = load_pdf()
    print(f"Loaded {len(text)} characters")
    print("/n")

    docs = text_to_chunks(text)
    print(f"Created {len(docs)} chunks")
    print("/n")

    store_docs(docs)
    print("Stored in Chroma DB ✅")

if __name__ == '__main__':
    main()