# bound TensorFlow runtime retention to disposable trial and SHAP workers.

from __future__ import annotations
import multiprocessing
import traceback


def _close_process(process, started):
    if started:
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        process.close()


def _task_worker(sender, worker, args):
    """run one disk-persisting task; no TensorFlow objects cross the pipe."""
    try:
        sender.send(("done", worker(*args)))
    except BaseException:
        sender.send(("error", traceback.format_exc()))
    finally:
        sender.close()


def run_isolated_mlp_task(worker, *args):
    """use the same spawn/pipe/reaping policy for one disposable SHAP seed."""
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_task_worker, args=(sender, worker, args))
    started = False
    try:
        process.start()
        started = True
        sender.close()
        while True:
            if receiver.poll(.2):
                try:
                    kind, value = receiver.recv()
                except EOFError as exc:
                    raise RuntimeError(f"MLP SHAP worker closed without completing (exit code {process.exitcode}).") from exc
                if kind != "done":
                    raise RuntimeError(f"MLP SHAP worker failed:\n{value}")
                process.join(timeout=10)
                if process.is_alive() or process.exitcode != 0:
                    raise RuntimeError(f"MLP SHAP worker did not exit cleanly (exit code {process.exitcode}).")
                return value
            if not process.is_alive():
                raise RuntimeError(f"MLP SHAP worker exited without completing (exit code {process.exitcode}).")
    finally:
        sender.close()
        receiver.close()
        _close_process(process, started)


def _trial_worker(sender, config, params, data):
    # import inside the spawned worker, no study/Trial/sampler crosses the pipe.
    from .models.mlp import MLP
    from .tuning import _iter_fold_scores

    try:
        for value in _iter_fold_scores(config, MLP(), data, params):
            sender.send(("score", value))
        sender.send(("done", None))
    except BaseException:
        sender.send(("error", traceback.format_exc()))
    finally:
        sender.close()


def iter_isolated_mlp_scores(config, params, data, trial_number):
    """stream the same 10 AUCs, always reap the worker, including on interruption."""
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_trial_worker, args=(sender, config, params, data))
    started = False

    try:
        process.start()
        started = True
        sender.close()

        while True:
            if receiver.poll(0.2):
                try:
                    kind, value = receiver.recv()
                except EOFError as exc:
                    raise RuntimeError(f"MLP trial {trial_number} worker closed without completing (exit code {process.exitcode}).") from exc
                if kind == "score":
                    yield value
                elif kind == "done":
                    break
                else:
                    raise RuntimeError(f"MLP trial {trial_number} worker failed:\n{value}")
            elif not process.is_alive():
                raise RuntimeError(f"MLP trial {trial_number} worker exited without completing (exit code {process.exitcode}).")
        process.join(timeout=10)
        if process.is_alive() or process.exitcode != 0:
            raise RuntimeError(f"MLP trial {trial_number} worker did not exit cleanly (exit code {process.exitcode}).")
    finally:
        sender.close()
        receiver.close()

        _close_process(process, started)
