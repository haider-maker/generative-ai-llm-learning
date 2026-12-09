# Enhance LLMs Using RAG and Hugging Face

## Overview

This project implements a Retrieval-Augmented Generation (RAG) system using Hugging Face Transformers and FAISS.

The system is designed to answer questions about company HR policies. It combines a Dense Passage Retriever (DPR) to retrieve relevant information with GPT-2 to generate responses based on the retrieved context.

## Objectives

- Understand the main components of a RAG architecture.
- Implement dense passage retrieval using DPR.
- Generate contextual responses using GPT-2.
- Integrate FAISS for efficient similarity search.
- Explore how generation parameters influence response quality.

## Implementation

### 1. Dataset Preparation

- Downloaded the company HR policies text file.
- Extracted and separated the document into individual policy passages.
- Combined policy headings with their corresponding content to preserve context.

### 2. Document Embeddings Using DPR

- Loaded the pretrained `facebook/dpr-ctx_encoder-single-nq-base` model and tokenizer.
- Tokenized the policy passages.
- Generated dense contextual embeddings.
- Obtained a 768-dimensional vector for each passage.

### 3. FAISS Vector Index

- Created a FAISS index using `IndexFlatL2`.
- Added the document embeddings to the index.
- Used Euclidean distance-based similarity search to retrieve relevant passages.

### 4. Question Encoding and Retrieval

- Loaded `facebook/dpr-question_encoder-single-nq-base`.
- Converted user questions into dense embeddings.
- Searched the FAISS index to retrieve the top three relevant passages.
- Evaluated retrieval results using different HR policy questions.

### 5. GPT-2 Response Generation

- Loaded the pretrained GPT-2 model and tokenizer.
- Constructed prompts using the retrieved policy context and user questions.
- Generated responses based on the supplied context.
- Compared generation using multiple retrieved passages and the top-ranked passage.

### 6. Generation Parameter Tuning

Experimented with three generation configurations by adjusting:

- `max_length`
- `min_length`
- `length_penalty`
- `num_beams`

Evaluated the generated responses based on relevance, conciseness, repetition and factual correctness.

## Key Observations

- DPR successfully generated embeddings for the HR policy passages.
- FAISS retrieved the relevant Smoking Policy as the top-ranked result for the question: "Where is smoking permitted on company premises?"
- Using only the top-ranked passage provided GPT-2 with more focused context than using three retrieved passages.
- Changing generation parameters influenced the length and structure of generated responses.
- Increasing the number of beams did not guarantee factual accuracy or relevance.

## Limitations

- The policy document is divided into passages using document-specific text preprocessing.
- GPT-2 is a pretrained language model rather than an instruction-tuned question-answering model.
- Generated responses sometimes contained irrelevant or unsupported information despite retrieving the correct policy passage.
- Generation parameter tuning alone could not resolve the model's factual accuracy limitations.

## Conclusion

This lab demonstrates the core RAG workflow, combining dense retrieval with language generation.

It highlights the importance of both retrieval quality and the generator's ability to interpret and use retrieved information. A relevant retrieved passage does not automatically guarantee a correct generated answer.

The implementation provides practical experience with DPR, vector indexing, semantic retrieval, Hugging Face Transformers and GPT-2 generation.