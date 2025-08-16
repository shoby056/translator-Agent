# pip install openai-agents        # (Note) Install library for AI agents
# pip install python-dotenv        # (Note) Install library to load .env variables into Python

# Agents library se required classes import kar rahe hain
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig, function_tool
# .env file ka data load karne ka function
from dotenv import load_dotenv
# OS module (system ke environment variables access karne ke liye)
import os
# Async programming ka module
import asyncio

# .env file load karna (jitne variables usme hain unhe environment me set karega)
load_dotenv()

# .env file se GEMINI_API_KEY variable ka value lena
gemini_api_key = os.getenv("GEMINI_API_KEY")
# API key print karna (debugging ke liye)
print(gemini_api_key)

# Agar API key nahi mili to error raise kar dena aur program rok dena
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set. Please ensure it is defined in your .env file.")

# Gemini API ke liye ek OpenAI-compatible client create karna
external_client = AsyncOpenAI(
    api_key=gemini_api_key,  # API key set karna
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",  # Gemini ka OpenAI-style endpoint
)

# Gemini AI model ka reference create karna
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",       # Model ka naam
    openai_client=external_client   # Model ke liye jo client banaya use connect karna
)

# Run configuration set karna (model, provider, tracing off)
config = RunConfig(
    model=model,                    # Model assign karna
    model_provider=external_client, # Provider assign karna
    tracing_disabled=True            # Tracing logs off karna
)

# Agent: Translator
translator = Agent(
    name="Multi-Language Translator",
    instructions="""
You are a translation agent.

You may receive prompts in either:
1. English (e.g., "Translate this from English to Korean: Hello")
2. Roman Urdu (e.g., "hello ko korean main translate kar do")

In Roman Urdu, the sentence structure is usually:
"<text> ko <target_language> main translate kar do"

You must detect the intent and convert the sentence into a proper translation from the implied source language (usually English) to the target language.

Only return the translated text. Do not add any explanation.
"""
)

response = Runner.run_sync(
    translator,
    input="is ko translate kar do hindi me : Hello, how are you?", # "Translate this from English to anylanguage: Hello"
    run_config=config
)
# AI ka output print karna
print(response)
