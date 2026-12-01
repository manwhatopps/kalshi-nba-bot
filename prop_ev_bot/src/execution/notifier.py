"""Alerts to Discord and/or Telegram. Optional: with no webhook configured it only writes to the log. A failed alert
never stops the bot and never raises."""
from __future__ import annotations

import logging

import httpx

log = logging.getLogger("prop_ev_bot")


class Notifier:
    def __init__(self, settings, transport: httpx.AsyncBaseTransport | None = None):
        self.discord, self.tg_token, self.tg_chat = settings.discord_webhook_url, settings.telegram_bot_token, settings.telegram_chat_id
        self._transport = transport
        self.sent: list[str] = []

    @property
    def configured(self) -> bool:
        return bool(self.discord or (self.tg_token and self.tg_chat))

    async def send(self, text: str) -> bool:
        """True if at least one channel accepted the message."""
        log.info(text)
        self.sent.append(text)
        if not self.configured:
            return False
        ok = False
        async with httpx.AsyncClient(timeout=10, transport=self._transport) as h:
            if self.discord:
                try:
                    ok |= (await h.post(self.discord, json={"content": text[:1900]})).status_code < 300
                except Exception as e:                                  # an alert must never take the bot down
                    log.warning("discord alert failed: %s", type(e).__name__)
            if self.tg_token and self.tg_chat:
                try:
                    r = await h.post(f"https://api.telegram.org/bot{self.tg_token}/sendMessage", json={"chat_id": self.tg_chat, "text": text[:4000]})
                    ok |= r.status_code < 300
                except Exception as e:
                    log.warning("telegram alert failed: %s", type(e).__name__)
        return ok
