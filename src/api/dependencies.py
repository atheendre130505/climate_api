from fastapi import Header, HTTPException, status
import os


def verify_api_key(x_api_key: str | None = Header(default=None)):
	"""Simple API key auth dependency (optional enhancement)."""
	expected = os.getenv("API_KEY")
	if expected and x_api_key != expected:
		raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API Key")

