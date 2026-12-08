#!/usr/bin/env python3
"""Space debris catalog-disagreement demo.

The Flask app propagates archived element sets with SGP4 and compares them
with later catalog states for the same object. It does not estimate reentry
dates, collision probabilities, or absolute position accuracy.
"""

import os
from datetime import datetime, timezone

from app import create_app

start_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_application():
    """Create the Flask app for the current FLASK_ENV setting."""
    environment = os.environ.get("FLASK_ENV", "development")
    app = create_app(environment)
    app.config["START_TIME"] = start_time
    return app


app = create_application()


def main():
    """Run the local dashboard. Sample data is read from the repository."""
    environment = os.environ.get("FLASK_ENV", "development")
    port = int(os.environ.get("PORT", 5000))
    debug_mode = environment == "development"
    print("Space Debris Risk Assessment")
    print(f"Environment: {environment}")
    print(f"Port: {port}")
    print("Primary question: disagreement between an older SGP4 forecast and a later catalog estimate.")
    print("The legacy decay experiment is disabled. Reentry dates are not estimated.")
    print(f"http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=debug_mode, threaded=True)


if __name__ == "__main__":
    main()
