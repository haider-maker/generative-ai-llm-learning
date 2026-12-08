# Building AI Agents from Scratch with Python

## Overview

This project implements a simple multi-agent AI assistant using Python. It demonstrates how different specialized agents can work together to process user queries, retrieve information, interact with external APIs, and maintain short-term memory.

The assistant supports two main capabilities:

- **Weather assistance:** Retrieves current weather information for a specified city using the OpenWeather API.
- **Restaurant assistance:** Answers questions about a fictional restaurant, The Daily Dish, using information extracted from a PDF FAQ document.

The project was developed as part of the IBM Generative AI Engineering with LLMs specialization.

## Architecture

The system consists of the following components:

| Component | Responsibility |
|---|---|
| MemoryAgent | Stores and retrieves previous weather information using a Python dictionary. |
| WeatherAgent | Retrieves current weather data through the OpenWeather API and uses MemoryAgent to recall previous readings. |
| DailyDishAgent | Retrieves relevant restaurant answers using TF-IDF vectorization and cosine similarity. |
| QueryProcessor | Preprocesses user queries and expands selected keywords using a simple synonym dictionary. |
| Query Router | Determines whether a query should be handled by the WeatherAgent or DailyDishAgent. |
| Chatbot | Coordinates the agents and provides an interactive conversation interface. |

### Processing workflow

1. The user submits a question through the terminal.
2. The query router identifies the appropriate agent.
3. The QueryProcessor preprocesses restaurant-related questions.
4. The selected agent processes the request.
5. The assistant returns the response to the user.

## Technologies Used

- Python 3.12
- Requests – API communication
- NumPy – Numerical operations
- Scikit-learn – TF-IDF vectorization and cosine similarity
- PyPDF2 – PDF text extraction
- python-dotenv – Environment variable management
- OpenWeather API – Current weather information

## Project Structure

```text
building_ai_agents_from_scratch_lab/
│
├── data/
│   └── The-Daily-Dish-FAQ.pdf
│
├── outputs/
│
├── main.py
├── requirements.txt
├── README.md
└── .env
```

**Note:** The `.env` file contains the private API key and is excluded from Git. The `outputs/` directory is reserved for generated files.

## Setup and Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
```

Navigate to the project directory:

```bash
cd building_ai_agents_from_scratch_lab
```

### 2. Activate the Python environment

Activate your existing Conda environment:

```bash
conda activate llm-course
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the OpenWeather API key

Create a `.env` file in the project directory:

```text
OPENWEATHER_API_KEY=your_api_key_here
```

Replace the placeholder with your own API key from [OpenWeather](https://openweathermap.org/api).

**Important:** Never upload your `.env` file or expose your API key in source code.

### 5. Run the application

```bash
python main.py
```

## Example Interaction

```text
Welcome to The Daily Dish AI Assistant!
Ask me about weather or our restaurant.
Type 'exit' to quit.

You: What is the weather in Berlin?

Assistant: The current weather in Berlin is fog
with a temperature of -0.3°C.

You: Where is your restaurant located?

Assistant: The Daily Dish is located at
125 Madison Avenue, New York, NY 10016, USA.

You: Do you offer vegetarian food?

Assistant: Yes. Our menu includes vegetarian choices
such as roasted vegetable pasta, seasonal salads,
and a grilled halloumi bowl.
```

*Weather output varies according to live API data.*

## Key Learning Outcomes

Through