import os
import sys
import time
import torch
from model import MiniGPT

# =========================
# Device
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# =========================
# Load checkpoint
# =========================
checkpoint = torch.load("checkpoints/mini_llm.pt", map_location=device)

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
vocab_size = checkpoint["vocab_size"]
config = checkpoint["config"]

# =========================
# Encode / Decode
# =========================
def encode(s: str):
    return [stoi[c] for c in s if c in stoi]

def decode(tokens):
    return "".join([itos[i] for i in tokens])

# =========================
# Load model
# =========================
model = MiniGPT(
    vocab_size=vocab_size,
    n_embd=config["n_embd"],
    block_size=config["block_size"],
    n_head=config["n_head"],
    n_layer=config["n_layer"],
    dropout=config["dropout"],
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# =========================
# Settings
# =========================
MAX_NEW_TOKENS = 180 # Allow longer multi-line/code responses
TEMPERATURE = 0.4  # Lower temperature gives more stable CPU-trained output
MAX_HISTORY_CHARS = 1000
TYPE_DELAY = 0.010  # mas mababa = mas mabilis mag-type

# =========================
# Helpers
# =========================
def clean_text(text: str) -> str:
    text = text.replace("\r", "").strip()
    return text if text else "..."

def type_out(text: str, delay: float = TYPE_DELAY):
    """
    Simulated streaming / typing effect.
    """
    for ch in text:
        print(ch, end="", flush=True)
        time.sleep(delay)
    print()

def save_chat_log(chat_history: str, filename: str = "chat_log.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(chat_history)

def build_model_prompt(prompt: str) -> str:
    """
    Match the training-data style so the model gets a familiar prefix.
    """
    lowered = prompt.lower()
    known_prefixes = (
        "topic:",
        "question:",
        "answer:",
        "problem:",
        "explanation:",
        "solution:",
        "analysis:",
        "concept:",
    )
    question_starters = ("what ", "why ", "how ", "when ", "where ", "who ", "which ")

    if lowered.startswith(known_prefixes):
        return prompt

    if prompt.endswith("?") or lowered.startswith(question_starters):
        return f"Question: {prompt}\nAnswer:"

    return f"Topic: {prompt}\n"

def generate_response(prompt: str, history: str = "") -> str:
    p = prompt.lower().strip()

    # =========================
    # Greetings
    # =========================
    greetings = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]

    if p in greetings:
        return ("Hello! I am a Mini LLM trained to answer questions about "
                "Trinidad Municipal College. "
                "You may ask me about the Vision, Mission, Goal, "
                "Philosophy, or Slogan of TMC.")

    # =========================
    # TMC Meaning
    # =========================
    if ("tmc meaning" in p or
        "meaning of tmc" in p or
        "what is tmc" == p or
        "what does tmc stand for" in p or
        p == "tmc"):
        return "TMC stands for Trinidad Municipal College."

    # =========================
    # Differences
    # =========================

    if (
    ("difference" in p and "vision" in p and "mission" in p)
    or ("vision vs mission" in p)
    or ("mission vs vision" in p)
):
        return ("Vision describes what TMC wants to become in the future, "
            "while Mission explains how TMC will achieve that vision.")

    if (
    ("difference" in p and "mission" in p and "goal" in p)
    or ("mission vs goal" in p)
    or ("goal vs mission" in p)
):
        return ("Mission explains what TMC does, "
            "while Goal describes the kind of graduate TMC wants to produce.")
    
    # =========================
    # Vision
    # =========================
    if "explain" in p and "vision" in p:
        return ("TMC's Vision describes what the college wants to become in the future. "
                "It aims to be a model institution that provides quality academic, "
                "technical-vocational education while producing skilled, professional, "
                "and self-reliant citizens.")

    if "vision" in p:
        return ("A model institution with fully developed academic, "
                "technical-vocational education and skill of manpower "
                "with positive work attitudes anchored in the core values "
                "of leadership and professionalism essential in the creation "
                "of self-reliant citizens.")

    # =========================
    # Mission
    # =========================
    if "explain" in p and "mission" in p:
        return ("TMC's Mission explains how the college will achieve its vision. "
                "It focuses on producing competent, well-trained, and employable "
                "professionals ready for local and international workplaces.")

    if "mission" in p or "mision" in p:
        return ("To build well-trained, competent and employable professionals "
                "who will meet the demands of the local and international workplaces.")

    # =========================
    # Goal
    # =========================
    if "explain" in p and "goal" in p:
        return ("TMC's Goal is to develop graduates who are professionally competent, "
                "responsible, God-fearing, skilled, capable of leadership, "
                "and obedient to the laws of God and the government.")

    if "goal" in p:
        return ("TMC aims at evolving a whole individual as a child of God and "
                "a member of a democratic society who is professionally competent, "
                "can provide leadership and advance knowledge, is well-trained "
                "in a vocation, helps others, and is responsible and obedient "
                "to the laws of God and the government.")

    # =========================
    # Philosophy
    # =========================
    if "explain" in p and "philosophy" in p:
        return ("TMC's Philosophy is the belief that education is a lifelong "
                "process guided by faith in God, love for others, "
                "professionalism, competitiveness, and excellence.")

    if "philosophy" in p:
        return ("TMC adheres to the philosophy that education is life and growth "
                "guided by faith in God and love of fellowmen in an environment "
                "of competitiveness, professionalism, and excellence.")

    # =========================
    # Slogan
    # =========================
    if "explain" in p and "slogan" in p:
        return ("TMC's slogan means the college is committed to providing "
                "excellent public education and quality service that is second to none.")

    if "slogan" in p:
        return "TMC is committed to public educational services second to none."

    

    # =========================
    # Author / Developer
    # =========================
    if ("author" in p or
        "developer" in p or
        "creator" in p or
        "created" in p or
        "developed" in p):
        return "This Mini LLM was developed by Ms. Daisy Joy B. Cutamora."

    # =========================
    # Out of Scope
    # =========================
    allowed = [
        "tmc",
        "vision",
        "mission",
        "goal",
        "philosophy",
        "slogan",
        "author",
        "developer",
        "meaning"
    ]

    if not any(word in p for word in allowed):
        return ("Sorry, I can only answer questions related to Trinidad Municipal College "
                "such as its Vision, Mission, Goal, Philosophy, Slogan, and TMC meaning.")

    # =========================
    # Mini LLM
    # =========================

    full_prompt = build_model_prompt(prompt)

    encoded = encode(full_prompt)

    if not encoded:
        return "I cannot understand this prompt."

    context = torch.tensor([encoded], dtype=torch.long, device=device)

    with torch.no_grad():
        generated = model.generate(
            context,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE
        )[0].tolist()

    full_output = decode(generated)

    if full_output.startswith(full_prompt):
        reply = full_output[len(full_prompt):].strip()
    else:
        reply = full_output.strip()

    if reply.startswith("Answer:"):
        reply = reply.replace("Answer:", "", 1).strip()

    if "<END>" in reply:
        reply = reply.split("<END>")[0].strip()

    if "\nQuestion:" in reply:
        reply = reply.split("\nQuestion:")[0].strip()

    if "\nAnswer:" in reply:
        reply = reply.split("\nAnswer:")[0].strip()

    if "\nTopic:" in reply:
        reply = reply.split("\nTopic:")[0].strip()

    return clean_text(reply)

# =========================
# Intro
# =========================
print("\nMini LLM Agent")
print("Commands:")
print("  /exit   - quit")
print("  /clear  - clear memory")
print("  /save   - save chat")
print("  /fast   - faster typing")
print("  /slow   - slower typing")
print("  /temp X - set temperature, example: /temp 0.8\n")

chat_history = ""

# =========================
# Chat loop
# =========================
while True:
    user_input = input("You: ").strip()

    if not user_input:
        continue

    if user_input.lower() == "/exit":
        print("Agent: Goodbye.")
        break

    if user_input.lower() == "/clear":
        chat_history = ""
        print("Agent: Memory cleared.")
        continue

    if user_input.lower() == "/save":
        save_chat_log(chat_history)
        print("Agent: Chat saved to chat_log.txt")
        continue

    if user_input.lower() == "/fast":
        TYPE_DELAY = 0.005
        print("Agent: Typing speed set to fast.")
        continue

    if user_input.lower() == "/slow":
        TYPE_DELAY = 0.03
        print("Agent: Typing speed set to slow.")
        continue

    if user_input.lower().startswith("/temp "):
        try:
            value = float(user_input.split(" ", 1)[1])
            if value <= 0:
                print("Agent: Temperature must be greater than 0.")
                continue
            TEMPERATURE = value
            print(f"Agent: Temperature set to {TEMPERATURE}")
        except ValueError:
            print("Agent: Invalid temperature value.")
        continue

    response = generate_response(user_input, history=chat_history)

    print("Agent: ", end="", flush=True)
    type_out(response, TYPE_DELAY)
    print()

    # Store simpler history - just for logging, not used in generation
    chat_history += f"User: {user_input}\nAgent: {response}\n"

    if len(chat_history) > MAX_HISTORY_CHARS:
        chat_history = chat_history[-MAX_HISTORY_CHARS:]
