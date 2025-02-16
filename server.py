from flask import Flask, send_file, send_from_directory, jsonify
import os
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = Flask(__name__)

@app.route('/list-files')
def list_files():
    logger.debug("Entering list_files endpoint")
    try:
        current_dir = os.getcwd()
        logger.debug(f"Current working directory: {current_dir}")
        files = sorted([f for f in os.listdir(current_dir) if os.path.isfile(f)])
        logger.debug(f"Found files: {files}")
        return jsonify(files)
    except Exception as e:
        logger.error(f"Error in list_files: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.errorhandler(404)
def not_found_error(error):
    logger.error(f"404 error: {error}")
    return jsonify({"error": "Not found"}), 404

if __name__ == '__main__':
    logger.debug("Starting Flask application")
    app.run(host='0.0.0.0', port=8080)