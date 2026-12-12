import json
import logging
import urllib.request
import urllib.error
from typing import List, Optional

logger = logging.getLogger("notifications.telegram")
MAX_TELEGRAM_MESSAGE_LEN = 3900


def _split_telegram_chunks(message: str, max_len: int = MAX_TELEGRAM_MESSAGE_LEN) -> List[str]:
    """Split oversized messages on newline boundaries to stay under Telegram's 4096-char cap."""
    if len(message) <= max_len:
        return [message]
    chunks: List[str] = []
    current_lines: List[str] = []
    current_len = 0
    for line in message.splitlines():
        while len(line) > max_len:
            if current_lines:
                chunks.append("\n".join(current_lines))
                current_lines = []
                current_len = 0
            chunks.append(line[:max_len])
            line = line[max_len:]
        added_len = len(line) + (1 if current_lines else 0)
        if current_len + added_len > max_len and current_lines:
            chunks.append("\n".join(current_lines))
            current_lines = [line]
            current_len = len(line)
        else:
            current_lines.append(line)
            current_len += added_len
    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks or [message[:max_len]]


class TelegramNotifier:
    """
    Lightweight Telegram bot alert notifier.
    Dispatches formatted trade alerts, risk limit triggers, and daily summaries.
    Safe and fail-soft: network timeouts or missing credentials will never interrupt trading.
    """

    def __init__(self, bot_token: Optional[str] = None, chat_id: Optional[str] = None):
        self.bot_token = (bot_token or "").strip()
        self.chat_id = (chat_id or "").strip()
        self.enabled = bool(self.bot_token and self.chat_id)

    def _post_chunk(self, chunk: str) -> bool:
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True
        }

        try:
            req_data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=req_data,
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=3.5) as response:
                status = response.getcode()
                if 200 <= status < 300:
                    logger.debug("Telegram alert delivered successfully.")
                    return True
                else:
                    logger.warning("Telegram API returned non-200 status code: %d", status)
                    return False
        except urllib.error.HTTPError as e:
            # If HTML parsing fails (HTTP 400 Bad Request, e.g. unclosed tags or unescaped '<'),
            # retry sending without HTML parse_mode so critical trade/risk alerts are never dropped.
            if e.code == 400 and payload.get("parse_mode") == "HTML":
                try:
                    plain_payload = {
                        "chat_id": self.chat_id,
                        "text": chunk,
                        "disable_web_page_preview": True
                    }
                    fallback_data = json.dumps(plain_payload).encode("utf-8")
                    fallback_req = urllib.request.Request(
                        url,
                        data=fallback_data,
                        headers={"Content-Type": "application/json"}
                    )
                    with urllib.request.urlopen(fallback_req, timeout=3.5) as fb_response:
                        if 200 <= fb_response.getcode() < 300:
                            logger.info("Telegram alert delivered via plain text fallback after HTML parse error.")
                            return True
                except Exception as fb_err:
                    logger.warning("Failed to send Telegram alert on plain text fallback: %s", fb_err)
            logger.warning("Failed to send Telegram alert: %s", e)
            return False
        except (urllib.error.URLError, TimeoutError) as e:
            logger.warning("Failed to send Telegram alert: %s", e)
            return False
        except Exception as e:
            logger.warning("Unexpected error sending Telegram alert: %s", e)
            return False

    def send_message(self, message: str) -> bool:
        """
        Sends an HTML-formatted message to the configured Telegram chat, splitting oversized
        payloads safely on newline boundaries. Returns True if all chunks succeed.
        """
        if not self.enabled:
            logger.debug("Telegram notifications disabled (missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID).")
            return False

        all_ok = True
        for chunk in _split_telegram_chunks(message):
            if not self._post_chunk(chunk):
                all_ok = False
        return all_ok
