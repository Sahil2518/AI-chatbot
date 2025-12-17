import tkinter as tk
import random
import json
import torch
from model import NeuralNet
from main import tokenize, bag_of_words

# Load model and data
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with open("intents.json", "r") as f:
    intents = json.load(f)

FILE = "data.pth"
data = torch.load(FILE)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]
model_state = data["model_state"]

model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval()

bot_name = "Hope"

def get_response(msg):
    sentence = tokenize(msg)
    X = bag_of_words(sentence, all_words)
    X = X.reshape(1, X.shape[0])
    X = torch.from_numpy(X).to(device)

    output = model(X)
    _, predicted = torch.max(output, dim=1)
    tag = tags[predicted.item()]

    probs = torch.softmax(output, dim=1)
    prob = probs[0][predicted.item()]

    if prob.item() > 0.75:
        for intent in intents["intents"]:
            if tag == intent["tag"]:
                return random.choice(intent["responses"])
    return "I do not understand..."

# GUI setup
def send():
    user_input = entry.get()
    chat_log.insert(tk.END, f"You: {user_input}\n")
    response = get_response(user_input)
    chat_log.insert(tk.END, f"{bot_name}: {response}\n\n")
    entry.delete(0, tk.END)

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Chatbot - Hope")

    chat_log = tk.Text(root, height=20, width=50)
    chat_log.pack()

    entry = tk.Entry(root, width=40)
    entry.pack(side=tk.LEFT)

    send_button = tk.Button(root, text="Send", command=send)
    send_button.pack(side=tk.LEFT)

    root.mainloop()