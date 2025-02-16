from flask import Flask, jsonify, send_from_directory
import os

app = Flask(__name__)

@app.route('/')
def home():
    return send_from_directory('static', 'index.html')

@app.route('/test')
def test():
    return jsonify({"message": "test route works"})

@app.route('/list-files')
def list_files():
    try:
        # List files in the current directory
        files = sorted([f for f in os.listdir('static') if os.path.isfile(os.path.join('static', f))])
        return jsonify(files)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
