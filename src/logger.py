
import logging
import os
from datetime import datetime

# Create a folder for log files
LOG_FOLDER = "logs"
os.makedirs(LOG_FOLDER, exist_ok=True)

# Create a unique log file for each run
LOG_FILE = os.path.join(
    LOG_FOLDER,
    f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
)

# Configure logging
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Create a logger
logger = logging.getLogger(__name__)
