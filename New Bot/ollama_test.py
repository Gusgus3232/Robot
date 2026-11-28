
from intelligence.providers.ollama import OllamaProvider


brain = OllamaProvider()

messages = [
    {
        "role": "system",
        "content": (
            "You are the reasoning brain of an autonomous robot. "
            "You communicate clearly and think through instructions."
        )
    },
    {
        "role": "user",
        "content": "Introduce yourself and explain your role as a robot's brain."
    }
]

print("\nSending request to local brain...\n")

response = brain.chat(messages)

print("BRAIN RESPONSE:")
print(response["content"])

if response["thinking"]:
    print("\nTHINKING:")
    print(response["thinking"])
