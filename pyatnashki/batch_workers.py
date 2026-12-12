"""Рабочие процессы для независимых попыток решения."""
import multiprocessing
from multiprocessing.connection import wait
from time import monotonic

from .native_search import native_backend
from .pipeline import process_file


def _worker(connection, options, native, native_progress, native_weighted_ida):
    with connection:
        try:
            with native_backend(native, live_progress=native_progress, weighted_ida=native_weighted_ida):
                while True:
                    try:
                        path, limit, incumbent = connection.recv()
                    except EOFError:
                        return

                    def progress(result):
                        connection.send((False, result))

                    result = process_file(path, limit, **dict(options, incumbent=incumbent), progress=progress)
                    connection.send((True, result))
        except Exception as error:
            connection.send((None, error))


def attempts(take, count, options, native, deadline, *, native_progress=False, native_weighted_ida=False):
    context = multiprocessing.get_context("spawn")
    workers, active = {}, {}
    try:
        for _ in range(count):
            if deadline is not None and monotonic() >= deadline:
                break
            receiver, sender = context.Pipe()
            worker = context.Process(target=_worker,
                                      args=(sender, options, native, native_progress, native_weighted_ida))
            try:
                worker.start()
            except BaseException:
                receiver.close()
                raise
            finally:
                sender.close()
            workers[receiver] = worker

        idle = list(workers)
        while idle or active:
            if deadline is not None and monotonic() >= deadline:
                break
            while idle:
                task = take()
                if task is None:
                    break
                pipe = idle.pop()
                _, job, limit, incumbent, _ = task
                try:
                    pipe.send((job.path, limit, incumbent))
                except (BrokenPipeError, EOFError):
                    # Ошибка инициализации могла прийти до отправки первой задачи.
                    if pipe.poll():
                        try:
                            status, error = pipe.recv()
                        except EOFError:
                            pass
                        else:
                            if status is None:
                                raise error
                    raise RuntimeError(f"рабочий процесс завершился при обработке {job.path}") from None
                active[pipe] = task

            if not active:
                break
            seconds = None if deadline is None else max(0, deadline - monotonic())
            for pipe in wait(active, timeout=seconds):
                task = active[pipe]
                try:
                    done, result = pipe.recv()
                except EOFError:
                    raise RuntimeError(f"рабочий процесс завершился при обработке {task[1].path}") from None
                if done is None:
                    raise result
                if done:
                    del active[pipe]
                    idle.append(pipe)
                yield task, result, done
    finally:
        # После истечения срока активный процесс может находиться внутри Numba или C++.
        for pipe, worker in workers.items():
            pipe.close()
            if worker.is_alive():
                worker.kill()
        for worker in workers.values():
            worker.join()
            worker.close()
