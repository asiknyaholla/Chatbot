from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")

# Fix warning: set pad_token to eos_token
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = model.config.eos_token_id

# Use GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

print("🤖 AI Chatbot (type 'exit' to quit)\n")

chat_history_ids = None  # store conversation history

while True:
    user_input = input("You: ").strip()
    
    if user_input.lower() == "exit":
        print("Bot: Goodbye! 👋")
        break

    if user_input == "":
        print("Bot: Please say something! 😅")
        continue

    # Encode user input
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors="pt").to(device)
    attention_mask = torch.ones_like(new_input_ids).to(device)  # all tokens are valid

    # Append to chat history
    if chat_history_ids is not None:
        bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1)
        bot_attention_mask = torch.cat([torch.ones_like(chat_history_ids), attention_mask], dim=-1)
    else:
        bot_input_ids = new_input_ids
        bot_attention_mask = attention_mask

    # Generate response
    chat_history_ids = model.generate(
        bot_input_ids,
        attention_mask=bot_attention_mask,
        max_length=1000,
        pad_token_id=tokenizer.pad_token_id,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.7,
        eos_token_id=tokenizer.eos_token_id
    )

    # Decode only newly generated tokens
    bot_response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)

    # Ensure bot_response is never empty
    if bot_response.strip() == "":
        bot_response = "Hmm... I don't know what to say 🤔"

    print("Bot:", bot_response)

    # Keep last few exchanges to avoid memory issues
    if chat_history_ids.shape[-1] > 1000:
        chat_history_ids = chat_history_ids[:, -500:]
