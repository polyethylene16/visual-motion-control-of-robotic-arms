import time                

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TimeLog")
logger.info("test")
before = time.time()
                

time.sleep(2)
                

after = time.time()
total_time = after - before

logger.info("MotionPauseController: The Workflow Total time is %d",total_time)
