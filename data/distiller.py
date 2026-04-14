import os
import json
import random
import time
from google import genai

# ==========================================
# GEMINI KNOWLEDGE DISTILLATION SCRIPT
# ==========================================
# Run: pip install google-genai
# Note: Get a free API key from Google AI Studio

# 1. Put your API Key here!
API_KEY = "AIzaSyBCt-yfdq11s1TdJIGAXmVGE-ep-oktBYQ"
client = genai.Client(api_key=API_KEY)

# Using Gemini 2.0 Flash as it has a massive daily free tier quota (1,500+ requests)
MODEL_ID = 'gemini-2.0-flash'

# The exact complex data types and operations you requested
TOPICS = [
    "complex mathematical calculators and logic",
    "complex string operations, formatting, and regex",
    "list manipulations, tuples, and dynamic arrays",
    "dictionary mappings, iterations, and hash tables",
    "data structures: stacks and queues",
    "complex file operations (read, write, append, binary, JSON)",
    "object-oriented programming, classes and inheritance",
    "try-except error handling and logging",
    "recursive functions and dynamic programming",
    "sorting algorithms, searching, and permutations"
]

def generate_batch():
    """Asks Gemini to generate 5 flawless Python examples related to a random topic."""
    topic = random.choice(TOPICS)
    
    prompt = f"""
    You are an expert Python engineering instructor. 
    Generate 20 completely unique, flawless, and advanced Python programming tasks focused strictly on: {topic}.
    
    Format each pair EXACTLY like this with no other text:
    
    ---INSTRUCTION---
    Write a python function that parses a string and removes all vowels using regex.
    ---CODE---
    import re

    def remove_vowels(s):
        return re.sub(r'[aeiouAEIOU]', '', s)
    """
    
    try:
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
        )
        
        text = response.text
        blocks = text.split("---INSTRUCTION---")[1:]
        data = []
        for block in blocks:
            if "---CODE---" in block:
                instr, code = block.split("---CODE---")
                data.append({"instruction": instr.strip(), "code": code.strip()})
                
        return data
    except Exception as e:
        print(f"Error generating batch (Rate limit or bad JSON): {e}")
        return []

def run_distillation(target_samples=10000, out_file="gemini_distilled.jsonl"):
    total = 0
    print(f"🚀 Starting Distillation: Target {target_samples} flawless code snippets...")
    
    # Open file in append mode so you can stop and resume anytime
    with open(out_file, "a", encoding="utf-8") as f:
        while total < target_samples:
            batch = generate_batch()
            
            if not batch:
                time.sleep(4)  # Wait longer if there's an error/rate limit
                continue
                
            for item in batch:
                if "instruction" in item and "code" in item:
                    # Format EXACTLY as LiquidFormer expects for alignment!
                    formatted_text = f"[USER] {item['instruction'].strip()}\n[ASSISTANT]\n{item['code'].strip()}"
                    row = {"text": formatted_text, "type": "code"}
                    f.write(json.dumps(row) + "\n")
                    total += 1
                    
            print(f"✅ Generated {total} / {target_samples} perfect examples...")
            
            # Gemini Free Tier allows 15 Requests Per Minute (RPM)
            # Sleeping for 4 seconds avoids hitting the rate limit
            time.sleep(4) 

if __name__ == "__main__":
    # Start generating 20,000 samples!
    # Note: On the free tier, generating 20k examples might take a few hours. 
    # You can stop the script at any time (Ctrl+C) and it will save everything up to that point.
    run_distillation(target_samples=20000, out_file="data/raw/gemini_distilled.jsonl")
