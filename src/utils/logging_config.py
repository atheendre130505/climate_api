import logging
import sys
import json
from datetime import datetime


class JSONFormatter(logging.Formatter):
	"""Custom JSON formatter for structured logging."""
	
	def format(self, record):
		log_data = {
			"timestamp": datetime.utcnow().isoformat(),
			"level": record.levelname,
			"logger": record.name,
			"message": record.getMessage(),
			"module": record.module,
			"function": record.funcName,
			"line": record.lineno,
		}
		
		if record.exc_info:
			log_data["exception"] = self.formatException(record.exc_info)
		
		return json.dumps(log_data)


def setup_logging(level=logging.INFO):
	"""Setup structured logging configuration."""
	logger = logging.getLogger("carbon_emissions_api")
	logger.setLevel(level)
	
	# Avoid duplicate handlers in reload
	if logger.handlers:
		return logger
	
	# Console handler with JSON formatting
	console_handler = logging.StreamHandler(sys.stdout)
	console_handler.setFormatter(JSONFormatter())
	logger.addHandler(console_handler)
	
	return logger

