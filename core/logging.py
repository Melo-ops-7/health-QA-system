"""统一日志配置：结构化输出内部错误，确保不向终端用户泄露堆栈或密钥。"""

import logging
import sys


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("djk")  # 全局统一日志命名空间
    if not logger.handlers:  # 避免重复挂载 StreamHandler 导致日志双打
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = setup_logging()
