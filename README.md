### RETRIEVAL AUGMENTED GENERATION SYSYTEM

When working with traditional LLMs, there are several challenges that one is bound to face especially when you need information on a niche topic. 

The challenges include: hallucination, outdated information and out of context answers among others. This makes working with LLMs inefficient despite their advanced technology.


#### Project Overview 

This project features a Retrieval Augmented Generation system which answers questions about the Constitution of Kenya. 

The RAG works by;

- Taking in the Constitution of Kenya as a pdf
- Loads the data
- Splits it into chunks 
- Embedding chunks
- Stores the embedded chunks in a vector db.

#### Project Usage

The RAG generates responses according to questions by users about the Constitution of Kenya which is the context. Questions that are out of context are not answered but rather the user is encouraged to ask a question in the specified context.

The project has an interactive Streamlit interface that displays the questions by the user and the responses generated.