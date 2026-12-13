
from pathlib import Path
import wget
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import os
from langchain_ibm import WatsonxLLM
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain


# Define the document URL
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/6JDbUb_L3egv_eOkouY71A.txt"

# Define the local data directory
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

# Download the document
filename = data_dir / "companyPolicies.txt"

if not filename.exists():
    wget.download(url, out=str(filename))
    print("\nDocument downloaded successfully!")
else:
    print("Document already exists.")

# Load the document
with open(filename, "r", encoding="utf-8") as file:
    company_policies = file.read()
'''
# Inspect the document
print("\nDocument loaded successfully!")
print("Total characters:", len(company_policies))
print("\nFirst 1000 characters:\n")
print(company_policies[:1000])
'''
# Configure the text splitter
text_splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=1000,
    chunk_overlap=0
)

# Split the company policy document
chunks = text_splitter.split_text(company_policies)

# Convert text chunks into LangChain Document objects
documents = [
    Document(
        page_content=chunk,
        metadata={"source": "companyPolicies.txt"}
    )
    for chunk in chunks
]
# Initialize the Hugging Face embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
# Create the ChromaDB vector store
docsearch = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)
model_id = "meta-llama/llama-4-maverick-17b-128e-instruct-fp8"
llm = WatsonxLLM(
    model_id=model_id,
    url=os.getenv("WATSONX_URL"),
    apikey=os.getenv("WATSONX_APIKEY"),
    project_id=os.getenv("WATSONX_PROJECT_ID"),
    params={
        "decoding_method": "greedy",
        "max_new_tokens": 200
    }
)
prompt_template = """Use the following pieces of context to answer the question.
If you don't know the answer, just say that you don't know.
Do not make up an answer.

Provide a clear and detailed answer based only on the context.

Context: {context}

Question: {question}

Helpful Answer:"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

memory = ConversationBufferMemory(
    memory_key="chat_history",
    input_key="question",
    output_key="answer",
    return_messages=True
)

qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=docsearch.as_retriever(
        search_kwargs={"k": 2}
    ),
    memory=memory,
    combine_docs_chain_kwargs={"prompt": PROMPT},
    return_source_documents=True
)

# First question
question = "What is the mobile phone policy?"

response = qa.invoke({"question": question})

print("\nQuestion:", question)
print("\nAnswer:", response["answer"])

# Follow-up question
follow_up = "What am I not allowed to do?"

response = qa.invoke({"question": follow_up})

print("\nFollow-up Question:", follow_up)
print("\nAnswer:", response["answer"])