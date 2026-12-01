"""Gmail and Google Calendar hooks that need no API keys or sign-in setup.

- Email: a Gmail compose link (opens a pre-filled draft in the browser; you press Send) and a mailto: link
  (opens your default mail app).
- Calendar: an "Add to Google Calendar" link and a standard .ics file (works in Google Calendar, Outlook,
  Apple Calendar).

Nothing is sent automatically - you always review and click Send / Save yourself.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from urllib.parse import quote, urlencode
from zoneinfo import ZoneInfo

DEFAULT_TZ = "Asia/Kolkata"


def gmail_compose_url(to: str, subject: str, body: str) -> str:
    return "https://mail.google.com/mail/?" + urlencode(
        {"view": "cm", "fs": "1", "to": to, "su": subject, "body": body}, quote_via=quote)


def mailto_url(to: str, subject: str, body: str) -> str:
    return f"mailto:{quote(to)}?" + urlencode({"subject": subject, "body": body}, quote_via=quote)


def _utc(dt: datetime, tz: str) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo(tz))
    return dt.astimezone(timezone.utc)


def _stamp(dt: datetime) -> str:
    return dt.strftime("%Y%m%dT%H%M%SZ")


def google_calendar_url(title: str, start: datetime, minutes: int = 60, details: str = "",
                        location: str = "", tz: str = DEFAULT_TZ) -> str:
    s = _utc(start, tz)
    e = s + timedelta(minutes=minutes)
    return "https://calendar.google.com/calendar/render?" + urlencode(
        {"action": "TEMPLATE", "text": title, "dates": f"{_stamp(s)}/{_stamp(e)}", "details": details,
         "location": location, "ctz": tz}, quote_via=quote)


def _ics_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def make_ics(title: str, start: datetime, minutes: int = 60, details: str = "", location: str = "",
             tz: str = DEFAULT_TZ, reminder_minutes: int = 60) -> str:
    """A single-event iCalendar file with a reminder alarm."""
    s = _utc(start, tz)
    e = s + timedelta(minutes=minutes)
    lines = [
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//jobhunt-assistant//EN", "CALSCALE:GREGORIAN",
        "BEGIN:VEVENT",
        f"UID:{uuid.uuid4()}@jobhunt-assistant",
        f"DTSTAMP:{_stamp(datetime.now(timezone.utc))}",
        f"DTSTART:{_stamp(s)}", f"DTEND:{_stamp(e)}",
        f"SUMMARY:{_ics_escape(title)}",
        f"DESCRIPTION:{_ics_escape(details)}",
        f"LOCATION:{_ics_escape(location)}",
        "BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{_ics_escape(title)}",
        f"TRIGGER:-PT{reminder_minutes}M", "END:VALARM",
        "END:VEVENT", "END:VCALENDAR",
    ]
    return "\r\n".join(lines) + "\r\n"
