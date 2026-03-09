import os
from openai import OpenAI

# Your API key
os.environ["OPENAI_API_KEY"] = None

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
