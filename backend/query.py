import argparse
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()


CHROMA_PATH = "chroma"

# Prompt template for the LLM

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
Dont add the line based on context and sources if the answer is not found in the context.
Make sure to provide a concise and accurate answer with a one liner description if needed and nothing additional.
""" 

def main():

    # Creating a Command Line Interface for querying the database
    parser = argparse.ArgumentParser(description="Query the document database")
    parser.add_argument("Question", type=str, help="The question to ask the LLM")
    args = parser.parse_args()
    query_text = args.Question



    # Preparing the Data Base
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}  # Use "cpu" if no GPU is available
        )
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    # Searching the database for relevant documents
    retriever = db.similarity_search_with_relevance_scores(query_text, k=3)

    if len(retriever) == 0 or retriever[0][1] < 0.1:  # Lowered threshold to 0.1
        print(f"Unable to find matching results.")
        return
    
    # Print scores for debugging
    # for i, (doc, score) in enumerate(retriever):
    #     print(f"Match {i+1} score: {score}")
    

    # Adding context to the prompt
    context = "\n\n".join([doc.page_content for doc, _score in retriever])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context, question=query_text)
    # print(f"\nPrompt to LLM:\n{prompt}")

    # Generating the answer using LLM
    model = ChatGroq(
        temperature=0.7,
        model_name="llama-3.3-70b-versatile"
    )
    response = model.invoke(prompt)
    # Extract just the content from the response
    response_text = response.content if hasattr(response, 'content') else str(response)

    # Format sources to be more readable
    sources = [doc.metadata.get("source", "").replace("data\\Alice\\", "") for doc, _score in retriever]
    sources = list(set(sources))  # Remove duplicates
    
    # Print the clean response
    print(f"\nAnswer: {response_text}")
    if sources:
        print(f"\nSource: {', '.join(sources)}")


if __name__ == "__main__":
    main()