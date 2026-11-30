"""Перевод zh -> ru с несколькими провайдерами и безопасным fallback.

Порядок попыток:
  1) встроенный офлайн-перевод (для готовых примеров);
  2) кэш в памяти;
  3) Google Translate (deep-translator);
  4) MyMemory (deep-translator) — запасной бесплатный сервис;
Если все онлайн-сервисы недоступны, анализ всё равно работает, а в ответе приходит понятная ошибка.
Причина каждой неудачи пишется в терминал сервера (logger pinmood.translate).
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout

from ..config import settings
from .examples import OFFLINE_TRANSLATIONS

log = logging.getLogger("pinmood.translate")

COOLDOWN_S = 15  # сколько секунд не дёргать провайдера после сетевой ошибки


class Translator:
    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tr")
        # отдельный пул для пакетного перевода, чтобы не было взаимной блокировки с _pool
        self._outer = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tr-batch")
        self._cache: dict[str, str] = {}
        self._cooldown: dict[str, float] = {}
        self.providers: list[tuple[str, callable]] = []
        self.last_error: str | None = None
        if not settings.translate_enabled:
            log.info("Перевод выключен (TRANSLATE_ENABLED=false)")
            return
        try:
            from deep_translator import GoogleTranslator, MyMemoryTranslator

            self.providers = [
                ("google", lambda t: GoogleTranslator(source="zh-CN", target="ru").translate(t[:4500])),
                ("mymemory", lambda t: MyMemoryTranslator(source="zh-CN", target="ru-RU").translate(t[:480])),
            ]
        except ImportError:
            self.last_error = "библиотека deep-translator не установлена: pip install deep-translator"
            log.warning(self.last_error)

    @property
    def available(self) -> bool:
        return bool(self.providers)

    def _try(self, name, fn, text):
        if time.time() < self._cooldown.get(name, 0):
            raise RuntimeError("пауза после ошибки")
        try:
            res = self._pool.submit(fn, text).result(timeout=settings.translate_timeout)
        except FutTimeout:
            self._cooldown[name] = time.time() + COOLDOWN_S
            raise RuntimeError(f"таймаут {settings.translate_timeout:.0f} c")
        except Exception as e:
            self._cooldown[name] = time.time() + COOLDOWN_S
            raise RuntimeError(f"{type(e).__name__}: {e}")
        if not res or not str(res).strip() or "MYMEMORY WARNING" in str(res).upper():
            raise RuntimeError(f"пустой/некорректный ответ: {res!r}")
        return str(res).strip()

    def translate(self, text: str) -> dict:
        text = (text or "").strip()
        if not text:
            return {"text": "", "ok": False, "source": None, "error": "пустой текст"}
        if text in OFFLINE_TRANSLATIONS:
            return {"text": OFFLINE_TRANSLATIONS[text], "ok": True, "source": "offline", "error": None}
        if text in self._cache:
            return {"text": self._cache[text], "ok": True, "source": "cache", "error": None}
        if not self.providers:
            return {"text": None, "ok": False, "source": None,
                    "error": self.last_error or "переводчик выключен"}

        errors = []
        for name, fn in self.providers:
            try:
                res = self._try(name, fn, text)
                self._cache[text] = res
                self.last_error = None
                return {"text": res, "ok": True, "source": name, "error": None}
            except Exception as e:
                errors.append(f"{name}: {e}")
                log.warning("Перевод через %s не удался — %s", name, e)
        self.last_error = "; ".join(errors)
        return {"text": None, "ok": False, "source": None,
                "error": "нет доступа к сервисам перевода (проверьте интернет). Детали в терминале сервера"}

    def translate_many(self, texts: list[str]) -> list[dict]:
        return list(self._outer.map(self.translate, texts)) if texts else []


translator = Translator()
