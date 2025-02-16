from flask import Flask, jsonify, send_from_directory
app = Flask(__name__)

@app.route('/')
def home():
    return send_from_directory('static', 'index.html')

@app.route('/test')
def test():
    return jsonify({"message": "test route works"})

@app.route('/list-files')
def list_files():
    return jsonify({"message": "list-files route works"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)