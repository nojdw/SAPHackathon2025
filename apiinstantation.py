import os
from openai import OpenAI

# Your API key
os.environ["OPENAI_API_KEY"] = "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"

client = OpenAI()

try:
    print("Testing connection to OpenAI...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Say hello world."}]
    )
    print("Connection successful! Response from AI:")
    print(response.choices[0].message.content)
except Exception as e:
    print("Connection failed.")
    print(f"Error: {e}")