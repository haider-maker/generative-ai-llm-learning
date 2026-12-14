# LangChain RAG Application

## Overview
A Retrieval-Augmented Generation (RAG) application built using LangChain, Hugging Face embeddings, ChromaDB and IBM watsonx.ai. It enables users to query company policies, retrieve relevant information and receive context-aware responses.

## Tech Stack
- Python 3.12
- LangChain
- Hugging Face (`all-MiniLM-L6-v2`)
- ChromaDB
- IBM watsonx.ai
- Meta Llama 4 Maverick

## Implementation

1. **Document Processing:** Loaded company policies, split text into chunks and created LangChain Document objects.

2. **Vector Indexing:** Generated 384-dimensional embeddings and stored them in ChromaDB.

3. **LLM Integration:** Integrated Meta Llama 4 Maverick through IBM watsonx.ai.

4. **Retrieval and Generation:** Implemented RetrievalQA chains and custom prompt templates for context-grounded responses.

5. **Conversational Memory:** Integrated ConversationBufferMemory and ConversationalRetrievalChain to support multi-turn conversations and follow-up questions.

6. **AI Agent Development:** Extend the RAG application into an AI agent capable of selecting and executing tools using LangChain, integrated with document retrieval and conversational memory. *(Planned)*

## Setup

1. Activate the Conda environment:
   `conda activate llm-course`

2. Install dependencies:
   `pip install -r requirements.txt`

3. Configure IBM watsonx.ai environment variables:
   - `WATSONX_APIKEY`
   - `WATSONX_PROJECT_ID`
   - `WATSONX_URL`

4. Run the application:
   `python main.py`

## Project Structure

```text
LangChain RAG Application/
├── data/
│   └── companyPolicies.txt
├── outputs/
├── main.py
├── requirements.txt
└── README.md
```

## Key Learning Outcomes
- Building RAG pipelines with LangChain.
- Working with embeddings and vector databases.
- Integrating hosted LLMs through IBM watsonx.ai.
- Designing retrieval chains and custom prompts.
- Implementing conversational memory.
- Developing tool-enabled AI agents.