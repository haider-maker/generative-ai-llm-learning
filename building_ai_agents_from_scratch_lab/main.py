import requests
import re
import numpy as np
import os
from dotenv import load_dotenv
load_dotenv()
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity



class MemoryAgent:
    def __init__(self):
        # Initialize an empty dictionary to store agent memory
        # This acts as shared context across multiple agents
        self.memory = {}

    def store(self, key, value):
        """
        Store information in memory using a key-value pair.
        Example:
        key   -> 'last_weather_query'
        value -> 'Weather in Bangalore is 28°C'
        """
        self.memory[key] = value

    def recall(self, key=None):
        """
        Retrieve information from memory.

        - If a specific key is provided, return the stored value.
        - If no key is provided, return the entire memory dictionary.
        """
        if key:
            return self.memory.get(key)
        return self.memory


class WeatherAgent:
    # Initialize the Weather Agent
    # - api_key: OpenWeather API key
    # - memory_agent: shared memory agent to store past weather data
    def __init__(self, api_key, memory_agent):
        self.api_key = api_key
        self.memory = memory_agent
        self.url = "http://api.openweathermap.org/data/2.5/weather"

    # Generate a weather response for a given city
    def answer(self, city):
        # Prepare query parameters for the API call
        params = {
            "q": city,
            "appid": self.api_key,
            "units": "metric"
        }

        # Call the OpenWeather API
        res = requests.get(self.url, params=params)
        
        print("Requested city:", city)
        print("API status code:", res.status_code)
        print("API response:", res.text)

        # Handle API errors or failed requests
        if res.status_code != 200:
            return "I couldn’t retrieve the weather right now."

        # Parse the JSON response
        data = res.json()

        # Retrieve previous weather data for this city from memory
        previous = self.memory.recall(city)

        # Store the current weather data in memory
        self.memory.store(city, data["main"])

        # Construct a natural-language weather response
        response = (
            f"The current weather in {city} is {data['weather'][0]['description']} "
            f"with a temperature of {data['main']['temp']}°C."
        )

        # If previous data exists, add contextual comparison
        if previous:
            response += f" Earlier it was {previous['temp']}°C."

        # Return the final response to the user
        return response

# Path to the Daily Dish FAQ PDF file
FAQ_PDF = "data/The-Daily-Dish-FAQ.pdf"

def load_faq_pdf(pdf_path):
    # Create a PDF reader object
    reader = PdfReader(pdf_path)

    # Initialize an empty string to store extracted text
    text = ""

    # Loop through each page in the PDF
    for page in reader.pages:
        # Extract text from the page and append it
        text += page.extract_text()

    # Return the complete extracted text
    return text


# Extract all text content from the FAQ PDF
faq_text = load_faq_pdf(FAQ_PDF)

def clean_text(text):
    # Replace multiple spaces, newlines, or tabs with a single space
    cleaned_text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing whitespace
    return cleaned_text.strip()

def parse_faq(text):
    # Initialize an empty list to store the parsed Q&A pairs
    faq_pairs = []

    # Define a regex pattern to match numbered FAQ question-answer blocks
    pattern = r"Q:\s*(.*?)\s*A:\s*(.*?)(?=\s*\d+\.\s*Q:|Note:\s*The restaurant|\Z)"
    # Find all matches of the pattern in the text
    matches = re.findall(pattern, text, re.DOTALL)

    # Loop over each matched question-answer tuple
    for q, a in matches:
        # Append a dictionary with cleaned question and answer
        faq_pairs.append({
            "question": clean_text(q.lower()),
            "answer": clean_text(a)
        })

    # Return the list of structured Q&A dictionaries
    return faq_pairs


# Parse the FAQ text into structured data
faq_data = parse_faq(faq_text)

# Extract just the list of questions
faq_questions = [item["question"] for item in faq_data]

# Extract just the list of answers
faq_answers = [item["answer"] for item in faq_data]


class QueryProcessor:
    def process(self, query):
        # Convert the entire query to lowercase
        query = query.lower()

        # Remove punctuation and special characters
        query = re.sub(r"[^\w\s]", "", query)

        # Define a dictionary of synonyms to expand the query
        synonyms = {
            "location": "located address",
            "where": "located address",
            "reservation": "reserve booking",
            "menu": "food dishes",
            "fish": "seafood"
        }

        # Loop through the synonyms dictionary
        for k, v in synonyms.items():
            # If the keyword exists in the query, append its synonym
            if k in query:
                query += " " + v

        # Return the processed query
        return query

class DailyDishAgent:
    def __init__(self, questions, answers):
        # Store the list of answers corresponding to FAQ questions
        self.answers = answers

        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        # Convert FAQ questions into TF-IDF vectors
        self.doc_vectors = self.vectorizer.fit_transform(questions)

    # Find the most relevant answer for a user query
    def answer(self, query):
        # Transform the user query using the same vectorizer
        query_vector = self.vectorizer.transform([query])

        # Compute cosine similarity against stored FAQ vectors
        similarities = cosine_similarity(
            query_vector, self.doc_vectors
        )[0]

        # Find the index of the most similar question
        best_idx = np.argmax(similarities)

        # Check whether the similarity score meets the threshold
        if similarities[best_idx] < 0.08:
            return None

        # Return the corresponding answer
        return self.answers[best_idx]


def route_query(query):
    # Define keywords that indicate a weather-related query
    weather_keywords = [
        "weather", "rain", "raining", "forecast",
        "temperature", "hot", "cold", "humidity"
    ]

    # Convert the query to lowercase
    query = query.lower()

    # Check for weather-related keywords
    for word in weather_keywords:
        if word in query:
            return "weather"

    # Default to DailyDishAgent
    return "daily_dish"


# Initialize the query processor
query_processor = QueryProcessor()

# Initialize a shared memory agent
memory_agent = MemoryAgent()

# Load the OpenWeather API key
WEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
print("API key loaded:", bool(WEATHER_API_KEY))
# Initialize the WeatherAgent
weather_agent = WeatherAgent(WEATHER_API_KEY, memory_agent)

# Initialize the DailyDishAgent
daily_dish_agent = DailyDishAgent(faq_questions, faq_answers)

# Define the restaurant city
RESTAURANT_CITY = "New York"


def chatbot(user_query):
    # Determine which agent should handle the query
    agent_type = route_query(user_query)

    # Handle weather-related queries
    if agent_type == "weather":
        # Extract the city name from the query
        city = user_query.split()[-1].strip("?")

        # Get weather information
        return weather_agent.answer(city)

    # Handle restaurant-related queries
    elif agent_type == "daily_dish":
        # Preprocess the user's query
        processed_query = query_processor.process(user_query)

        # Retrieve the relevant FAQ answer
        response = daily_dish_agent.answer(processed_query)

        # Handle cases where no relevant answer is found
        if response is None:
            return "I'm sorry, I couldn't find an answer to your question."

        return response


if __name__ == "__main__":
    print("Welcome to The Daily Dish AI Assistant!")
    print("Ask me about weather or our restaurant.")
    print("Type 'exit' to quit.\n")

    while True:
        user_query = input("You: ")
        print("DEBUG INPUT:", repr(user_query))

        # Exit the chatbot
        if user_query.lower().strip() == "exit":
            print("Goodbye!")
            break

        # Process the user query
        response = chatbot(user_query)

        # Display the agent's response
        print("Assistant:", response)
