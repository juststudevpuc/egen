from flask import Flask, jsonify, render_template
from flask_cors import CORS
from src.sheets_utils import get_sheet

app = Flask(__name__, template_folder="../frontend/templates", static_folder="../frontend/static")
CORS(app)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/attendance")
def attendance():
    sheet = get_sheet()
    rows = sheet.get_all_values()
    return jsonify(rows)

if __name__ == "__main__":
    app.run(port=5000, debug=True)
