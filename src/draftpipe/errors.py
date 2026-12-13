"""Коды возврата (ТЗ §3.4) и ошибка, которая несёт такой код."""

OK = 0
INTERNAL = 1   # непредвиденное исключение; в ТЗ не описан, означает ошибку в коде
CONFIG = 2
NO_DATA = 3
ASR = 4
LLM = 5
CHECKS = 6
INTEGRITY = 7


class PipelineError(Exception):
    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code = code
        self.reason = reason
