# Generative AI and LLM Engineering

A practical learning portfolio documenting my progression through the **IBM Generative AI Engineering with LLMs Specialization**, including foundational concepts, model training and fine-tuning, reward modelling, AI agents, and Retrieval-Augmented Generation (RAG) applications.

This repository records the concepts, tools, experiments, practical labs, and projects developed throughout the specialization. The emphasis is on understanding how the components of modern Generative AI systems work together and how they can be applied to practical problems.

> **Learning status:** Courses 1–6 completed. Course 7 in progress.

---

## 1. Learning Roadmap

The specialization has provided a structured progression through the main components of Generative AI engineering.

| Stage | Focus | Main areas |
|---|---|---|
| Course 1 | Generative AI foundations | LLMs, model architectures, tokenisation and text generation |
| Course 2 | Deep learning foundations | PyTorch, tensors, embeddings and text classification |
| Course 3 | NLP and Transformers | Word2Vec, attention, BERT, GPT and language modelling |
| Course 4 | Fine-tuning LLMs | Pretrained models, supervised fine-tuning and LoRA |
| Course 5 | Advanced fine-tuning approaches | Preference data, reward modelling and model evaluation |
| Course 6 | AI agents, RAG and LangChain | Agent workflows, retrieval systems and conversational RAG |
| Course 7 | Generative AI applications with RAG and LangChain | Document loaders, text splitting, embeddings, vector stores and retrieval strategies |

---

## 2. Technical Learning and Course Progression

### Course 1 – Generative AI Foundations

**Focus:** Understanding the fundamentals of Generative AI and Large Language Models.

Topics covered:
- Generative AI fundamentals and applications.
- Large Language Models and their capabilities.
- Transformer-based language models.
- Tokenisation and text generation.
- Encoder-only, decoder-only and encoder-decoder architectures.
- Introduction to Hugging Face Transformers.

Key architectural understanding:
- GPT uses a decoder-only architecture and autoregressive text generation.
- BERT uses an encoder-only architecture and bidirectional context.
- T5 uses an encoder-decoder architecture.
- Tokenisation converts text into numerical token representations that models can process.

### Course 2 – Deep Learning and PyTorch

**Focus:** Understanding the deep-learning foundations used in NLP and language models.

Topics covered:
- PyTorch fundamentals.
- Tensors and neural network operations.
- Vocabulary creation and tokenisation.
- Word embeddings.
- Text classification.
- Model training and evaluation.
- AG News dataset.

Technologies:
- Python
- PyTorch
- NumPy
- Hugging Face Transformers
- Tokenizers

Practical learning included working with text data, preparing inputs for neural networks, and understanding the relationship between token representations, embeddings and model predictions.

### Course 3 – NLP and Transformer Architectures

**Focus:** Understanding how language representations and Transformer architectures process natural language.

Topics covered:
- Natural Language Processing fundamentals.
- Word embeddings and Word2Vec.
- Continuous Bag of Words (CBOW).
- Skip-gram.
- Transformer architecture and attention mechanisms.
- BERT and GPT.
- Masked Language Modelling.
- Bidirectional and autoregressive learning.

Important concepts:
- CBOW predicts a target word using surrounding context words.
- Skip-gram predicts surrounding words from a target word.
- BERT uses masked language modelling.
- GPT learns to predict subsequent tokens autoregressively.

### Course 4 – Transformers and Fine-Tuning

**Focus:** Loading pretrained language models and adapting them to specific tasks.

Topics covered:
- Loading pretrained models from Hugging Face.
- Tokeniser and model configuration.
- Text generation and inference.
- Fine-tuning pretrained language models.
- PyTorch training workflows.
- Supervised Fine-Tuning (SFT).
- Hugging Face TRL and SFTTrainer.
- Parameter-Efficient Fine-Tuning (PEFT).
- Low-Rank Adaptation (LoRA).

Practical work included:
- Loading `facebook/opt-350m`.
- Working with the `timdettmers/openassistant-guanaco` dataset.
- Implementing supervised fine-tuning workflows.
- Instruction fine-tuning with the CodeAlpaca 20k dataset.
- Configuring LoRA adapters.

**LoRA configuration used in the instruction fine-tuning work:**

```python
LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1,
    task_type=TaskType.CAUSAL_LM
)
```

Important concepts:
- LoRA introduces trainable low-rank adaptation matrices into selected model layers.
- The rank controls the dimensionality of the low-rank updates.
- PEFT reduces the number of trainable parameters compared with full-model fine-tuning.
- SFT trains a pretrained model to follow instruction-response examples.

**Instruction fine-tuning experiment:**

- Base model: `facebook/opt-350m`
- Dataset: CodeAlpaca 20k
- Dataset size: 20,022 examples
- Training split: 16,017 examples
- Evaluation split: 4,005 examples
- Trainable parameters: 1,572,864
- Total model parameters: 332,769,280
- Trainable parameter percentage: approximately 0.4727%

The experiment provided practical experience with dataset preparation, parameter-efficient adaptation, training configuration and evaluation.

### Course 5 – Different Approaches to Fine-Tuning

**Focus:** Exploring reward modelling and preference-based learning as part of LLM alignment workflows.

Topics covered:
- Reward modelling fundamentals.
- Preference datasets.
- Chosen and rejected responses.
- Preference data preprocessing.
- Sequence classification.
- Pairwise preference evaluation.

Practical reward-modelling work:

- Dataset: `Dahoas/synthetic-instruct-gptj-pairwise`
- Base model: GPT-2 configured for sequence classification.
- Output: A scalar reward score for an input sequence.
- Preference examples: Chosen and rejected response pairs.
- Evaluation: Pairwise preference accuracy.

Key concepts:
- A reward model learns to assign scores to responses based on preference examples.
- Chosen and rejected responses provide comparative training signals.
- Pairwise preference accuracy measures how often the model assigns a higher score to the preferred response.
- Reward modelling is one component of broader LLM alignment workflows.

### Course 6 – Fundamentals of AI Agents Using RAG and LangChain

**Focus:** Building practical agent workflows and retrieval-based knowledge applications.

This course included three major practical projects.

#### Project 1 – Building AI Agents from Scratch

Developed a Python-based multi-agent instruction assistant.

Main components:
- Chatbot interface.
- QueryProcessor.
- Keyword-based query routing.
- WeatherAgent.
- DailyDishAgent.
- MemoryAgent.
- OpenWeather API integration.
- PDF-based FAQ retrieval.

Technologies and libraries:
- Python
- Requests
- NumPy
- PyPDF2
- scikit-learn
- python-dotenv

Implementation concepts:

**Query processing and routing**
- Process incoming user queries.
- Identify the intended task through keyword-based routing.
- Direct queries to the appropriate agent.

**WeatherAgent**
- Retrieves weather information through the OpenWeather API.
- Uses shared memory to retain previously retrieved weather data by city.

**DailyDishAgent**
- Uses PDF-based FAQ information.
- Extracts and prepares FAQ questions.
- Applies TF-IDF vectorisation and cosine similarity to identify relevant answers.

**MemoryAgent**
- Maintains dictionary-based shared memory for the assistant workflow.

Key learning outcomes:
- Agent-based application structure.
- Query processing and task routing.
- API integration.
- Shared memory.
- Document text extraction.
- TF-IDF and cosine similarity for retrieval.

#### Project 2 – Enhancing LLMs Using RAG and Hugging Face

Implemented a Retrieval-Augmented Generation pipeline using Dense Passage Retrieval (DPR), FAISS and GPT-2.

**Architecture**

1. Load company HR policy documents.
2. Extract and prepare document paragraphs.
3. Generate context embeddings using a DPR context encoder.
4. Store the embeddings in a FAISS index.
5. Encode user questions using a DPR question encoder.
6. Retrieve the top three relevant passages.
7. Select the highest-ranked passage.
8. Construct a prompt using the retrieved context and original question.
9. Generate an answer using GPT-2.

**Models**
- `facebook/dpr-ctx_encoder-single-nq-base`
- `facebook/dpr-question_encoder-single-nq-base`
- `gpt2`

**Technologies**
- Python
- PyTorch
- Hugging Face Transformers
- FAISS
- NumPy

**Technical details**
- DPR context and question encoders produce 768-dimensional embeddings.
- Used `faiss.IndexFlatL2` for vector similarity search.
- Retrieved the top three passages.
- Passed the highest-ranked passage to GPT-2 for answer generation.
- Experimented with generation parameters including `max_length`, `min_length`, `length_penalty` and `num_beams`.

**Key learning outcomes**
- Understanding dense retrieval and embedding-based search.
- Implementing vector indexing and nearest-neighbour retrieval.
- Connecting retrieval with generative language models.
- Understanding the distinction between retrieval quality and generation quality.

An important observation was that retrieving a relevant passage does not guarantee that the language model will generate an accurate or relevant answer. Retrieval and generation must be evaluated as separate components.

#### Project 3 – Conversational RAG with LangChain

Built a conversational company-policy assistant using LangChain, ChromaDB, Hugging Face embeddings and IBM watsonx.ai.

**Architecture**

1. Load company policy documents.
2. Split documents into smaller chunks.
3. Convert chunks into LangChain Document objects.
4. Generate dense embeddings.
5. Store embeddings in ChromaDB.
6. Retrieve relevant documents for user questions.
7. Maintain conversation history.
8. Construct a custom prompt.
9. Generate responses using a hosted LLM.

**Technologies and libraries**
- LangChain
- langchain-community
- langchain-core
- langchain-ibm
- Hugging Face Sentence Transformers
- ChromaDB
- IBM watsonx.ai
- wget

**Text splitting**

Used `CharacterTextSplitter` with the following configuration:

```python
CharacterTextSplitter(
    separator="\n",
    chunk_size=1000,
    chunk_overlap=0
)
```

**Embedding model**

`sentence-transformers/all-MiniLM-L6-v2`

- 384-dimensional embeddings.
- CPU execution.
- Normalised embeddings.

**Vector database**
- ChromaDB.
- Persistent local vector storage.

**Conversational memory**

Used LangChain `ConversationBufferMemory`:

```python
ConversationBufferMemory(
    memory_key="chat_history",
    input_key="question",
    output_key="answer",
    return_messages=True
)
```

**Conversational retrieval**

Implemented using `ConversationalRetrievalChain.from_llm()` with:
- IBM watsonx.ai LLM.
- ChromaDB retriever.
- Top two retrieved documents.
- ConversationBufferMemory.
- Custom PromptTemplate.

**Hosted language model**

`meta-llama/llama-4-maverick-17b-128e-instruct-fp8`

Integrated through IBM watsonx.ai.

**Key learning outcomes**
- Document loading and text splitting.
- Dense embedding generation.
- Vector database construction and persistence.
- Similarity-based retrieval.
- Conversational retrieval.
- Question reformulation.
- Conversation memory.
- Prompt engineering.
- Hosted LLM integration.
- LangChain chains and orchestration.

**Important observations**
- ConversationBufferMemory retains conversation history during the current Python process.
- Restarting the application clears the in-memory conversation.
- Retrieved context does not guarantee a completely accurate response.
- Prompt instructions can reduce hallucinations but cannot eliminate them.
- Deterministic routing can be sufficient for simple workflows; more flexible agent orchestration is useful when tasks require dynamic tool selection.

A full LangChain agent implementation was deliberately deferred; the project focused on conversational retrieval and memory.

### Course 7 – Generative AI Applications with RAG and LangChain

<em>Status: In progress</em>

**Focus:** Understanding the components and techniques used to build document-based Generative AI applications with LangChain.

The first module covered document ingestion, text preprocessing, embeddings, vector stores and retrieval strategies.

**Document loaders studied**
- TXT files.
- PDF files.
- Markdown files.
- JSON files.
- CSV files.
- Websites using BeautifulSoup and WebBaseLoader.
- Word documents.
- UnstructuredFileLoader.

**Text splitters studied**
- Separator configuration.
- Chunk size.
- Chunk overlap.
- Length functions.
- CharacterTextSplitter.
- RecursiveCharacterTextSplitter.
- Code splitting.
- Markdown-header splitting.

**Embeddings and vector stores**
- Watsonx embeddings.
- ChromaDB.
- FAISS.
- LangChain document preprocessing.
- Vector storage and similarity search.

**Retrieval strategies studied**
- Vector Store Retriever.
- Multi-Query Retriever.
- Self-Query Retriever.
- Parent Document Retriever.
- Retriever-based application workflows.

**Additional concept**
- Comparison of Retrieval-Augmented Generation and InstructLab fine-tuning.

The course is still in progress. Further implementation details, project architecture, evaluation results and learning outcomes will be added after completing the corresponding labs. No final Course 7 project implementation is claimed here.

---

## 3. Technologies and Tools

The following technologies have been used or studied across the specialization.

| Area | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| NLP and LLMs | Hugging Face Transformers, Tokenizers |
| Model Fine-Tuning | PEFT, LoRA, TRL, SFTTrainer |
| Datasets | AG News, OpenAssistant Guanaco, CodeAlpaca, synthetic preference data |
| Embeddings | DPR, Sentence Transformers, watsonx embeddings |
| Vector Databases | FAISS, ChromaDB |
| RAG and Orchestration | LangChain, LangChain Community, LangChain IBM |
| AI Agents | Python agent workflows, query routing, shared memory |
| Document Processing | PyPDF2, document loaders, text splitters |
| APIs and Integration | Requests, OpenWeather API, IBM watsonx.ai |
| Interfaces | Chatbot interfaces and Gradio concepts |

This table combines tools used in practical implementations with technologies studied during the courses. It does not imply that every tool was used in every project.

---

## 4. Development Environment

Primary development setup:

- Operating system: Windows
- IDE: Visual Studio Code
- Python: 3.12
- Environment manager: Conda
- Main environment: `llm-course`

Repository location:

```text
E:\GenAI and LLM
```

Conda environment:

```text
E:\Conda\envs\llm-course
```

Python executable:

```text
E:\Conda\envs\llm-course\python.exe
```

The environment has included PyTorch, NumPy, Transformers, Sentence Transformers, Hugging Face Hub, FAISS, LangChain, ChromaDB, PEFT, TRL and other supporting libraries.

Package versions may differ between individual labs and execution environments. The installed versions should be checked before reproducing an experiment.

Some model fine-tuning experiments were conducted using Google Colab with a Tesla T4 GPU.

---

## 5. Key Engineering Lessons

The specialization has provided practical insights into the design and limitations of modern LLM applications.

1. **Model architecture matters:** Encoder-only, decoder-only and encoder-decoder models are designed for different learning and generation tasks.

2. **Fine-tuning has different approaches:** Full fine-tuning, supervised fine-tuning and parameter-efficient approaches such as LoRA involve different computational and training considerations.

3. **Retrieval and generation are separate components:** A RAG system can retrieve relevant information while the generator still produces an incorrect answer.

4. **Chunking influences retrieval:** Document splitting strategies and chunk configuration affect the information available to the retriever.

5. **Embeddings determine semantic representation:** The embedding model and vector representation influence similarity-based retrieval.

6. **Conversation memory has a lifecycle:** In-memory conversation history may be lost when an application process restarts unless persistence is implemented.

7. **Simple orchestration can be effective:** Deterministic routing can solve straightforward tasks without requiring a fully autonomous agent.

8. **Evaluation is essential:** Fine-tuning, preference learning, retrieval and generation each require appropriate evaluation rather than relying only on successful execution.

9. **Integration is a major part of AI engineering:** Useful applications require models, data sources, retrieval systems, APIs, memory and user interfaces to work together.

---

## 6. Repository Structure

The repository contains practical labs, experiments and project documentation developed throughout the specialization.

The main project areas include:

- AI agents built from scratch.
- RAG with Hugging Face and FAISS.
- Conversational RAG with LangChain and ChromaDB.
- LLM fine-tuning and instruction-following experiments.
- Reward modelling and preference learning.
- Additional course labs and learning materials.

Individual project directories contain their own implementation details and documentation.

---

## 7. Learning Objective

My objective throughout this specialization has been to move beyond understanding Generative AI concepts in isolation and develop the practical ability to build complete AI applications.

The learning progression has taken me from:
- Understanding Transformer architectures and language models.
- Preparing data and working with neural networks.
- Fine-tuning pretrained LLMs.
- Exploring preference-based reward modelling.
- Building agent workflows and retrieval systems.
- Developing conversational RAG applications.
- Studying more advanced document ingestion and retrieval strategies.

The broader objective is to continue developing practical expertise in **LLM engineering, RAG systems, AI agents and applied Generative AI applications**.

---

*This README is a specialization-level overview. Individual project READMEs should be consulted for implementation-specific details, code, diagrams, experiments and results.*