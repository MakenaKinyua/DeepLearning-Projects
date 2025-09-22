from dotenv import load_dotenv
import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma
from pipe import MiniEmbeddings

load_dotenv()


# connect to database
constitution_db = Chroma(
      collection_name="constitution",
      embedding_function=MiniEmbeddings(),
      persist_directory="./chroma_db"
   )

# retriever
retriever=constitution_db.as_retriever()

# llm
llm=ChatGroq(
    groq_api_key=os.getenv('GROQ_API_KEY'),
    model="llama-3.1-8b-instant",
    temperature=0.7
)

# template
template="""
Answer the questions according to the context which is the Constitution of Kenya.
If the questions are out of context, say that the question is out of context and tell the user to ask another question.
Do not answer a question that is out of context.
{context}
question:{question}
"""

def querrying(question, top_results=3):
    qa_chain=PromptTemplate(
        template=template,
        input_variables=["context","question"])
    chain=RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type_kwargs={"prompt":qa_chain},
        return_source_documents=True)
    
    answer=chain({"query":question})

    return answer['result']

def main():
    st.set_page_config(page_title="Chat with the Kenyan Constitution", page_icon=":scroll:")
    st.header("One on one with the Constitution :scroll:")

    # asking questions
    question=st.text_input("Ask a question about the constitution of Kenya:")
    if question:
        with st.spinner("Thinking..."):
            answer=querrying(question)
            st.write(answer)


if __name__ == '__main__':
    main()
