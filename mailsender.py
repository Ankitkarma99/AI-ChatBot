import os
import json
import base64
from datetime import datetime, timedelta

from dotenv import load_dotenv
from googleapiclient.discovery import build
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from email.mime.text import MIMEText

# Load .env variables
load_dotenv()

# Required OAuth scopes for Gmail + Calendar
SCOPES = [
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/calendar",
]


# ────────────────────────────── AUTH SYSTEM ────────────────────────────── #

def _get_google_credentials() -> Credentials:
    """
    Loads Google credentials from environment or local token.json.
    If expired / invalid, user auth browser popup will trigger automatically.
    """
    creds = None

    # Try loading pre-authorized session token
    stored_token = os.getenv("GOOGLE_TOKEN_JSON")
    if stored_token:
        try:
            creds = Credentials.from_authorized_user_info(json.loads(stored_token), SCOPES)
        except Exception:
            creds = None  # fallback to normal flow if parsing fails

    # If no valid creds → OAuth flow
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())

        else:
            raw_secret = os.getenv("GOOGLE_CREDENTIALS")
            if not raw_secret:
                raise RuntimeError("❗ GOOGLE_CREDENTIALS missing in environment")

            client_cfg = json.loads(raw_secret)
            flow = InstalledAppFlow.from_client_config(client_cfg, SCOPES)
            creds = flow.run_local_server(port=0)

        # Write new token to token.json so future sessions reuse
        with open("token.json", "w") as file:
            file.write(creds.to_json())

    return creds


# ────────────────────────────── MAIL SENDER ────────────────────────────── #

def send_email(recipient: str, subject: str, message_text: str) -> str:
    """
    Sends an email using Gmail API.
    Returns success status string.
    """
    creds = _get_google_credentials()
    service = build("gmail", "v1", credentials=creds)

    msg = MIMEText(message_text)
    msg["to"] = recipient
    msg["subject"] = subject

    raw_message = base64.urlsafe_b64encode(msg.as_bytes()).decode()
    response = (
        service.users().messages().send(userId="me", body={"raw": raw_message}).execute()
    )

    return f"📩 Email successfully sent to {recipient}."


# ────────────────────────────── CALENDAR SCHEDULER ────────────────────────────── #

def create_event(title: str, description: str, start_time: str, duration_minutes: int) -> str:
    """
    Schedules a Google Calendar event and returns meeting link.
    start_time: 'YYYY-MM-DDTHH:MM:SS'
    """
    creds = _get_google_credentials()
    service = build("calendar", "v3", credentials=creds)

    start_dt = datetime.fromisoformat(start_time)
    end_dt = start_dt + timedelta(minutes=duration_minutes)

    event_body = {
        "summary": title,
        "description": description,
        "start": {"dateTime": start_dt.isoformat(), "timeZone": "Asia/Kolkata"},
        "end": {"dateTime": end_dt.isoformat(), "timeZone": "Asia/Kolkata"},
        "conferenceData": {"createRequest": {"requestId": "meet-link-generate"}},
    }

    event = (
        service.events()
        .insert(calendarId="primary", body=event_body, conferenceDataVersion=1)
        .execute()
    )

    link = event.get("hangoutLink") or "No meeting link generated"
    return f"📅 Event Created!\n🔗 Google Meet: {link}"
