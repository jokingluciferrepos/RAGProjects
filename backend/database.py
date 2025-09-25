import os
import shutil
from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


DATA_PATH = "data/Alice"
CHROMA_DB_PATH = "chroma"


# Defining main function

def main():
 generate_data_store()

# Generating the data store by loading, splitting, and saving to DB
def generate_data_store():
    documents = load_data()
    minions = split_text(documents)
    save_to_db(minions)

# Loading data from the specified directory

def load_data():
    loader  = DirectoryLoader(DATA_PATH, glob="*.md")
    documents = loader.load()   
    return documents

# Splitting the documents into smaller chunks also prints some info

def split_text(documents=list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True,
    )

    minions = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(minions)} chunks.")

    document = minions[10]
    print(document.page_content)
    print(document.metadata)

    return minions


def save_to_db(minions=list[Document]):

    # Cleaning up the metadata and preparing for saving
    if os.path.exists(CHROMA_DB_PATH):
            shutil.rmtree(CHROMA_DB_PATH)

    # Initialize the embedding function
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cuda"}  # Use "cpu" if no GPU is available
        )

    # Creating a new database and saving to ChromaDB
    db = Chroma.from_documents(
        documents=minions,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH
    )
    print(f"Saved the {len(minions)} minions to Data Base at {CHROMA_DB_PATH}")



if __name__ == "__main__":
    main()