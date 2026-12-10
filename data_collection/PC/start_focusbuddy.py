"""Start PC activity and the browser receiver together in one terminal.

Run: py data_collection/PC/focusbuddy_pc_logger.py
Ctrl+C stops both collectors. Browser extension recording still requires opt-in.
"""

import argparse
import importlib
from pathlib import Path
import sys
from threading import Event, Thread


def run_collection(pc_logger, receiver):
    """Own both collectors' lifetimes; a failure in either stops the other."""
    log = pc_logger.log
    try:
        server = receiver.ReceiverServer((receiver.HOST, receiver.PORT), receiver.Handler)
    except OSError:
        log(f'[start] Cannot start the browser receiver on {receiver.HOST}:{receiver.PORT}. '
            'Stop any old receiver/collector with Ctrl+C, then run this command again.')
        return 1

    stop = Event()
    failures = []

    def serve():
        try:
            server.serve_forever(poll_interval=0.2)
        except Exception as error:
            failures.append(type(error).__name__)
            log(f'[browser] Receiver stopped ({type(error).__name__}); stopping PC collection too.')
        finally:
            if not stop.is_set() and not failures:
                failures.append('unexpected_stop')
                log('[browser] Receiver exited; stopping PC collection too.')
            stop.set()

    def prepare_sidebar():
        try:
            receiver.prepare_sidebar_support()
        except Exception:
            log('[sidebar] Optional detector unavailable; browser tab recording remains available.')

    worker = Thread(target=serve, name='focusbuddy-browser-receiver', daemon=True)
    preparation = Thread(target=prepare_sidebar, name='focusbuddy-sidebar-prepare', daemon=True)
    try:
        worker.start()
        if not stop.is_set():
            preparation.start()
        log('Starting FocusBuddy: PC software activity + browser tabs in one terminal.')
        log(f'One shared CSV folder: {pc_logger.DATA_FOLDER}')
        log(f'Browser receiver: http://{receiver.HOST}:{receiver.PORT}/health')
        log('Keep this terminal open. Press Ctrl+C once to stop both.\n')
        if not stop.is_set():
            pc_logger.main(stop_event=stop)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        # shutdown() must not be called on an HTTP server that never entered
        # serve_forever or already finished; the standard API can block there.
        if worker.is_alive():
            server.shutdown()
        server.server_close()  # Closes the opt-in native interaction monitor too.
        if worker.ident is not None:
            worker.join(timeout=3)
        log('FocusBuddy stopped: PC collection and browser receiver are both closed.')
    return 1 if failures else 0


def main(pc_logger=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pc-only', action='store_true', help='Run only the PC sampler for diagnostics')
    args = parser.parse_args()
    if pc_logger is None:
        pc_logger = importlib.import_module(
            '.focusbuddy_pc_logger', __package__) if __package__ else importlib.import_module('focusbuddy_pc_logger')
    if args.pc_only:
        pc_logger.main()
        return 0
    browser_directory = str(Path(__file__).resolve().parent / 'browser')
    if browser_directory not in sys.path:
        sys.path.insert(0, browser_directory)
    receiver = importlib.import_module('receiver')
    return run_collection(pc_logger, receiver)


if __name__ == '__main__':
    raise SystemExit(main())
