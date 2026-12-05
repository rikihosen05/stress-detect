from src.app import create_app, socketio
from src.app.session_service import initialize_database

app = create_app()

initialize_database()

if __name__ == "__main__":
    print("Starting Stress Detection Web Application...")

    socketio.run(
        app,
        host="127.0.0.1",
        port=5000,
        debug=True,
        allow_unsafe_werkzeug=True
    )