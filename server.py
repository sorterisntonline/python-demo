from flask import Flask, send_file, send_from_directory, jsonify
import os

app = Flask(__name__)

@app.route('/')
def home():
    return send_file('index.html')

@app.route('/list-files')
def list_files():
    files = sorted([f for f in os.listdir('.') if os.path.isfile(f)])
    return jsonify(files)

@app.route('/<path:filename>')
def serve_file(filename):
    return send_file(filename) if os.path.exists(filename) else ('File not found', 404)

if __name__ == '__main__':
    app.run(debug=True) 