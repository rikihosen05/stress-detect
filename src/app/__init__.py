
from flask import Flask
from flask_socketio import SocketIO

socketio = SocketIO(
    cors_allowed_origins=[],
    async_mode="threading"
)


from src.eeg.api import eeg_api


def create_app():
    app = Flask(__name__)
    app.register_blueprint(eeg_api)

    app.config["SECRET_KEY"] = "stress-detection-local-development"

    socketio.init_app(app)

    from src.app.routes import main

    app.register_blueprint(main)

    from src.eeg.isti_integration import isti_bp
    app.register_blueprint(isti_bp)
    from src.app.eeg_monitor_routes import eeg_monitor_bp
    app.register_blueprint(eeg_monitor_bp)
    return app
