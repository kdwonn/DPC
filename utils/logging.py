import logging
import sys

from termcolor import colored


class _ColorfulFormatter(logging.Formatter):
    LEVEL_COLORS = {
        logging.DEBUG: ("grey", []),
        logging.INFO: ("white", []),
        logging.WARNING: ("yellow", ["bold"]),
        logging.ERROR: ("red", ["bold"]),
        logging.CRITICAL: ("red", ["bold", "underline"]),
    }

    def __init__(self, name: str):
        super().__init__(
            fmt=colored("[%(asctime)s %(name)s]", "green") + " %(message)s",
            datefmt="%m/%d %H:%M:%S",
        )
        self._name_prefix = name + "."

    def format(self, record: logging.LogRecord) -> str:
        record.name = record.name.replace(self._name_prefix, "")
        msg = super().format(record)
        if record.levelno >= logging.WARNING:
            color, attrs = self.LEVEL_COLORS[record.levelno]
            level_tag = colored(record.levelname, color, attrs=attrs)
            msg = f"{level_tag} {msg}"
        return msg


def setup_logger(
    name: str = "dpc",
    level: str = "INFO",
    output_file: str | None = None,
    is_main_process: bool = True,
):
    """Create a colorful logger with rank-aware handlers.

    Multi-process behavior:
      - **stdout**: attached only when ``is_main_process=True``. Non-main
        ranks are silent on the terminal (no duplicated output under DDP).
      - **file**: attached on every rank when ``output_file`` is given.
        Pass a per-rank path like ``log_rank{i}.txt`` so each rank has its
        own file — useful when one rank OOMs / NaNs and you need its log.

    Application code calls ``logger.info(...)`` everywhere; rank gating
    happens transparently inside the handler set. Use
    ``accelerator.is_main_process`` for further fine-grained control (e.g.,
    don't even compute an expensive log payload off-main).
    """
    logger = logging.getLogger(name)
    logger.setLevel(level.upper())
    logger.propagate = False

    if not logger.handlers:
        if is_main_process:
            stream = logging.StreamHandler(stream=sys.stdout)
            stream.setFormatter(_ColorfulFormatter(name))
            logger.addHandler(stream)

        if output_file is not None:
            fh = logging.FileHandler(output_file)
            fh.setFormatter(
                logging.Formatter(
                    "[%(asctime)s %(name)s %(levelname)s] %(message)s",
                    datefmt="%m/%d %H:%M:%S",
                )
            )
            logger.addHandler(fh)

    return logger
