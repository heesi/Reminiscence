package com.reminiscence.web.schedule;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import com.reminiscence.web.service.TempStorageService;

/**
 * 定时清理 tmp 下过期的 job 目录。
 * TTL 与 StorageProperties.ttlHours 一致；仅删磁盘，JobCache 条目随 lookup 自然失效。
 */
@Component
public class TempCleanupScheduler {

    private static final Logger log = LoggerFactory.getLogger(TempCleanupScheduler.class);

    private final TempStorageService tempStorageService;

    public TempCleanupScheduler(TempStorageService tempStorageService) {
        this.tempStorageService = tempStorageService;
    }

    @Scheduled(fixedRate = 3600000)  // 每小时扫一遍过期 job 目录
    public void cleanupExpiredJobs() {
        try {
            int removed = tempStorageService.cleanupExpired();
            if (removed > 0) {
                log.info("已清理 {} 个过期临时任务目录", removed);
            }
        } catch (Exception ex) {
            log.warn("清理临时目录失败: {}", ex.getMessage());
        }
    }
}
