# app.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import gradio as gr

# -------------------------------
# Load GPT-Neo 125M Model
# -------------------------------
print("Loading IntelliTalk AI Model...")
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
model = AutoModelForCausalLM.from_pretrained("EleutherAI/gpt-neo-125M")
print("Model Loaded Successfully!")

# -------------------------------
# Function to generate concise AI answers
# -------------------------------
def generate_answer(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,  # keep answer short
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.5,  # lower temperature for concise answers
        pad_token_id=tokenizer.eos_token_id
    )
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Keep only the first sentence for conciseness
    answer = answer.split(".")[0] + "."
    return answer.strip()

# -------------------------------
# Gradio Chatbot Interface
# -------------------------------
iface = gr.Interface(
    fn=generate_answer,
    inputs=gr.Textbox(lines=2, placeholder="Ask IntelliTalk anything..."),
    outputs="text",
    title="IntelliTalk - Smart AI Chatbot",
    description="A smart AI chatbot that answers questions concisely and naturally."
)

# Launch the interface
iface.launch()
