import os
import wget
import torch
import numpy as np
import faiss


from transformers import (
    DPRContextEncoder,
    DPRContextEncoderTokenizer,
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizer,
    GPT2LMHeadModel,
    GPT2Tokenizer
)

# Download company policies dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(BASE_DIR, "data")

os.makedirs(data_dir, exist_ok=True)

filename = os.path.join(data_dir, "companyPolicies.txt")

url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/6JDbUb_L3egv_eOkouY71A.txt"

# Read company policies

with open(filename, "r", encoding="utf-8") as file:
    text = file.read()

print("\nCompany policies loaded successfully!")
print("Document length:", len(text))


# Split document into paragraphs
# Split document into paragraphs
raw_paragraphs = [
    p.strip()
    for p in text.split("\n\n")
    if p.strip()
]

# Combine headings with their content
paragraphs = []

for paragraph in raw_paragraphs:
    if paragraph.endswith("Policy") or paragraph.endswith("Conduct"):
        current_heading = paragraph
    else:
        if 'current_heading' in locals():
            paragraph = current_heading + "\n" + paragraph
            del current_heading

        paragraphs.append(paragraph)

print("Total passages:", len(paragraphs))

print("Total passages:", len(paragraphs))


# Tokenize company policy passages
# Load DPR Context Encoder and Tokenizer

context_tokenizer = DPRContextEncoderTokenizer.from_pretrained(
    "facebook/dpr-ctx_encoder-single-nq-base"
)

context_encoder = DPRContextEncoder.from_pretrained(
    "facebook/dpr-ctx_encoder-single-nq-base"
)


inputs = context_tokenizer(
    paragraphs,
    padding=True,
    truncation=True,
    max_length=256,
    return_tensors="pt"
)

# Generate context embeddings

with torch.no_grad():
    context_outputs = context_encoder(**inputs)

context_embeddings = context_outputs.pooler_output

# Convert embeddings to NumPy
context_embeddings = context_embeddings.cpu().numpy()


# Create FAISS index
dimension = context_embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# Add context embeddings to the index
index.add(context_embeddings)

print("FAISS index dimension:", index.d)
print("Total vectors indexed:", index.ntotal)

# Load DPR question encoder and tokenizer
question_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(
    "facebook/dpr-question_encoder-single-nq-base"
)

question_encoder = DPRQuestionEncoder.from_pretrained(
    "facebook/dpr-question_encoder-single-nq-base"
)

print("DPR question encoder loaded successfully.")

# Define a user question
question = "Where is smoking permitted on company premises?"

# Tokenize the question
question_inputs = question_tokenizer(
    question,
    return_tensors="pt"
)

# Generate question embedding
with torch.no_grad():
    question_outputs = question_encoder(**question_inputs)

question_embedding = question_outputs.pooler_output
question_embedding = question_embedding.cpu().numpy()

print("Question embedding shape:", question_embedding.shape)

# Search FAISS index for the top 3 relevant passages
k = 3

D, I = index.search(question_embedding, k)

print("Retrieved passages:\n")

for rank, idx in enumerate(I[0]):
    print(f"Rank: {rank + 1}")
    print(f"Distance: {D[0][rank]:.4f}")
    print(f"Passage: {paragraphs[idx]}")
    print("-" * 60)

# Load GPT-2 tokenizer and model
gpt2_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2")
def generate_answer(
    prompt,
    max_length,
    min_length,
    length_penalty,
    num_beams
):
    inputs = gpt2_tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=900
    )

    outputs = gpt2_model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=max_length,
        min_length=min_length,
        length_penalty=length_penalty,
        num_beams=num_beams,
        no_repeat_ngram_size=2,
        pad_token_id=gpt2_tokenizer.eos_token_id,
        early_stopping=True
    )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    return gpt2_tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )
# Set padding token
gpt2_tokenizer.pad_token = gpt2_tokenizer.eos_token

print("GPT-2 model loaded successfully.")

retrieved_context = paragraphs[I[0][0]]

prompt = f"""Context: {retrieved_context}

Question: {question}

Answer:"""

print("Prompt sent to GPT-2:\n")
print(prompt)

# Tokenize the prompt
inputs = gpt2_tokenizer(
    prompt,
    return_tensors="pt",
    truncation=True,
    max_length=900
)

answer_a = generate_answer(
    prompt,
    max_length=950,
    min_length=850,
    length_penalty=0.5,
    num_beams=1
)

print("Experiment A:\n", answer_a)

answer_b = generate_answer(
    prompt,
    max_length=950,
    min_length=850,
    length_penalty=1.0,
    num_beams=3
)

print("Experiment B:\n", answer_b)

answer_c = generate_answer(
    prompt,
    max_length=1000,
    min_length=900,
    length_penalty=2.0,
    num_beams=5
)

print("Experiment C:\n", answer_c)