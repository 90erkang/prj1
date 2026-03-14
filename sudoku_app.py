import os
from flask import Flask, render_template, request, jsonify
from sudoku_logic import generate_sudoku

app = Flask(__name__)

@app.route("/")
@app.route("/sudoku")
def index():
    return render_template("sudoku.html")

@app.route("/api/sudoku/new", methods=["GET"])
def get_new_sudoku():
    difficulty = request.args.get('difficulty', 'expert')
    data = generate_sudoku(difficulty)
    return jsonify(data)

if __name__ == "__main__":
    # Ensure templates and static dirs exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    print("Starting Sudoku app on http://127.0.0.1:5005")
    app.run(host='0.0.0.0', port=5005, debug=True)
