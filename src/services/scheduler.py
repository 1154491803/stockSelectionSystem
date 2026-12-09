"""
服务模块
=========

提供定时任务调度等服务功能。
"""

from datetime import datetime
from typing import Callable, List, Optional
import threading
import time

from src.config import Config, get_config


class Scheduler:
    """定时任务调度器"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.tasks = []
        self.running = False
        self.thread = None
    
    def add_task(self, name: str, interval: int, func: Callable) -> None:
        """添加定时任务"""
        task = {
            'name': name,
            'interval': interval,
            'func': func,
            'last_run': None
        }
        self.tasks.append(task)
    
    def start(self) -> None:
        """启动调度器"""
        if self.running:
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
    
    def stop(self) -> None:
        """停止调度器"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
    
    def _run(self) -> None:
        """运行调度循环"""
        while self.running:
            current_time = datetime.now()
            
            for task in self.tasks:
                should_run = False
                
                if task['last_run'] is None:
                    should_run = True
                else:
                    elapsed = (current_time - task['last_run']).total_seconds()
                    if elapsed >= task['interval']:
                        should_run = True
                
                if should_run:
                    try:
                        task['func']()
                        task['last_run'] = current_time
                    except Exception as e:
                        print(f"任务 {task['name']} 执行失败: {e}")
            
            time.sleep(60)
    
    def run_once(self, name: str, func: Callable) -> None:
        """立即运行一次任务"""
        try:
            func()
        except Exception as e:
            print(f"任务 {name} 执行失败: {e}")
