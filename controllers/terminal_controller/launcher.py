#!/usr/bin/env python3
"""
Launcher script for Terminal Use service executable.
"""

import logging
import multiprocessing
import sys
from pathlib import Path

from core.runtime import configure_logging, hide_console_window, log_runtime_context
from service_transport import uvicorn_tls_kwargs


LOG_FILE = configure_logging()
logger = logging.getLogger(__name__)
logger.info("Terminal Use executable logging configured at %s", LOG_FILE)


def main():
    """Main entry point for the Terminal Use service."""
    # CRITICAL: Required for multiprocessing to work with PyInstaller on Windows
    multiprocessing.freeze_support()

    try:
        # Handle PyInstaller bundled vs normal execution
        if getattr(sys, "frozen", False):
            # Running in PyInstaller bundle
            bundle_dir = sys._MEIPASS
            # Add the bundle directory to Python path
            sys.path.insert(0, bundle_dir)
        else:
            # Running in normal Python environment
            current_dir = Path(__file__).parent
            sys.path.insert(0, str(current_dir))

        hide_console_window(logger)
        log_runtime_context(logger)

        # Import and run the FastAPI app
        import uvicorn
        from main import app

        tls_kwargs = uvicorn_tls_kwargs()
        host = os.getenv("TERMINAL_HOST", "0.0.0.0")
        port = int(os.getenv("TERMINAL_PORT", "8002"))
        scheme = "https" if tls_kwargs else "http"
        logger.info("Starting Terminal Use service on %s://%s:%s...", scheme, host, port)

        # Run a single process for packaged executables. Uvicorn worker mode
        # can recursively spawn PyInstaller children.
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level="info",
            ws="websockets",
            ws_max_size=1024 * 1024 * 1024,
            **tls_kwargs,
        )

    except Exception as e:
        logger.error(f"Failed to start Terminal Use service: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
