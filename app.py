import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from huggingface_hub import snapshot_download

app = Flask(__name__)
CORS(app)  # allow Siteshare to call it

# Download private model from HF
HF_REPO = "B3V15/smile-ai-pro-database"
HF_TOKEN = os.environ.get("HF_TOKEN")
MODEL_DIR = snapshot_download(repo_id=HF_REPO, token=HF_TOKEN)

print(f"Model downloaded to: {MODEL_DIR}")

# Import your trained code
import sys
sys.path.insert(0, MODEL_DIR)
import smile_pro

@app.route("/")
def home():
    return jsonify({"status": "Smile Pro Backend is running!"})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    message = data.get("message", "")
    # Try to use your smile_pro.py generate function
    try:
        if hasattr(smile_pro, "generate"):
            reply = smile_pro.generate(message, model_dir=MODEL_DIR)
        elif hasattr(smile_pro, "chat"):
            reply = smile_pro.chat(message)
        else:
            reply = f"Smile Pro received: {message} (check smile_pro.py function name)"
        return jsonify({"reply": str(reply)})
    except Exception as e:
        return jsonify({"reply": f"Error: {str(e)}"}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)